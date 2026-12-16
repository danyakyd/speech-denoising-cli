"""Сравниваем два способа оценки шума при спектральном вычитании."""

from __future__ import annotations

import argparse
import hashlib
import math
import warnings
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts.issue3_common import METHODS, write_csv
from speech_denoise.cli import first_window
from speech_denoise.io import TARGET_SR, load_wav, save_wav
from speech_denoise.spectral import NoUsableWindowsError, spectral_subtraction
from speech_denoise.vad import NoPausesError, Segment, noise_pauses


def write_wav(path: Path, audio: np.ndarray, sr: int) -> np.ndarray:
    """Возвращает для PESQ/STOI именно те отсчёты WAV, которые получит ASR."""
    path.parent.mkdir(parents=True, exist_ok=True)
    save_wav(str(path), audio, sr)
    return sf.read(path, dtype="float32")[0]


def colored_noise(n: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Для розового шума амплитуда спектра убывает как 1/√f."""
    x = rng.standard_normal(n)
    if kind == "pink":
        spectrum = np.fft.rfft(x)
        spectrum[0] = 0
        spectrum[1:] /= np.sqrt(np.fft.rfftfreq(n)[1:])
        x = np.fft.irfft(spectrum, n=n)
    elif kind != "white":
        raise ValueError(f"Неизвестный тип шума: {kind}")
    return x.astype(np.float32)


def power(audio: np.ndarray) -> float:
    """Средняя мощность сигнала с накоплением в float64."""
    return float(np.mean(np.square(audio, dtype=np.float64)))


def mix_at_snr(
    clean: np.ndarray, noise: np.ndarray, snr_db: float
) -> tuple[np.ndarray, np.ndarray]:
    """Масштабирует шум до заданного SNR и вместе с речью ограничивает пик смеси."""
    if not clean.size or clean.shape != noise.shape:
        raise ValueError("Для SNR нужны непустые сигналы одинаковой длины")
    speech_rms, noise_rms = math.sqrt(power(clean)), math.sqrt(power(noise))
    if not all(math.isfinite(x) and x >= 1e-12 for x in (speech_rms, noise_rms)):
        raise ValueError("Нельзя задать SNR для тишины или некорректного сигнала")
    noise = noise * (speech_rms / 10 ** (snr_db / 20) / noise_rms)
    peak = float(np.max(np.abs(clean + noise)))
    scale = 0.98 / peak if peak > 0.98 else 1.0
    return (clean * scale).astype(np.float32), (noise * scale).astype(np.float32)


def snr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    """После обработки ошибка включает остаточный шум и искажения речи."""
    signal = max(power(reference), 1e-15)
    error = max(power(reference - estimate), 1e-15)
    return 10 * math.log10(signal / error)


def quality_scores(
    reference: np.ndarray, estimate: np.ndarray, sr: int
) -> tuple[float | str, float | str]:
    """Считает обе метрики или отмечает непригодную пару пустыми полями."""
    try:
        from pesq import BufferTooShortError, NoUtterancesError, pesq
        from pystoi import stoi
    except ImportError:
        warnings.warn("Для совместного сравнения WER, PESQ и STOI установите pesq и pystoi")
        return "", ""

    try:
        with warnings.catch_warnings():
            # На короткой речи pystoi предупреждает и возвращает служебное число.
            warnings.simplefilter("error", RuntimeWarning)
            p = float(pesq(sr, reference, estimate, "wb"))
            s = float(stoi(reference, estimate, sr, extended=False))
    except (BufferTooShortError, NoUtterancesError, RuntimeWarning) as exc:
        warnings.warn(f"Не удалось рассчитать PESQ/STOI: {exc}")
        return "", ""
    if not math.isfinite(p) or not math.isfinite(s):
        return "", ""
    return round(p, 4), round(s, 4)


def seed_for(file_id: str, noise: str, snr: int | None = None) -> int:
    """Фиксирует реализацию шума независимо от порядка входных файлов."""
    digest = hashlib.sha256(f"{file_id}|{noise}|{snr}|issue3-v1".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def load_straffic(path: Path) -> np.ndarray:
    """Читает один канал STRAFFIC_16k без пересчёта частоты и смешивания каналов."""
    with sf.SoundFile(path) as wav:
        if wav.format not in ("WAV", "WAVEX") or wav.channels != 1 or wav.samplerate != TARGET_SR:
            raise ValueError("Для DEMAND нужен один монофайл WAV из STRAFFIC_16k (16 кГц)")
        audio = wav.read(dtype="float32")
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError(f"Пустая или повреждённая запись DEMAND: {path}")
    return audio


def noise_conditions(
    sample_id: str, n: int, levels: list[int], traffic: np.ndarray | None
) -> Iterator[tuple[str, int, np.ndarray, int | None]]:
    """Выбирает непрерывный фрагмент улицы один раз на фразу для всех SNR."""
    if traffic is not None:
        if len(traffic) < n:
            raise ValueError(f"Запись DEMAND короче фразы {sample_id} ({len(traffic)} < {n})")
        start = seed_for(sample_id, "straffic") % (len(traffic) - n + 1)
        fragment = traffic[start:start + n]
        for level in levels:
            yield "straffic", level, fragment, start

    for kind in ("white", "pink"):
        for level in levels:
            rng = np.random.default_rng(seed_for(sample_id, kind, level))
            yield kind, level, colored_noise(n, kind, rng), None


def filter_pair(
    noisy: np.ndarray, sr: int
) -> tuple[np.ndarray, np.ndarray | None, list[Segment], str]:
    """Обрабатывает одну смесь двумя методами без подмены пропусков VAD первым окном."""

    def apply_filter(intervals: list[Segment]) -> np.ndarray:
        # Изолируем входы на случай, если фильтр меняет массив на месте.
        result = spectral_subtraction(noisy.copy(), sr, intervals)
        if result is None or result.shape != noisy.shape or not np.isfinite(result).all():
            raise ValueError("Некорректный результат фильтра: проверьте форму и отсчёты сигнала")
        return result

    first = apply_filter(first_window(noisy, sr))
    pauses = []
    try:
        pauses = noise_pauses(noisy.copy(), sr)
        if not pauses:
            raise NoPausesError("VAD не нашёл пригодных пауз")
        return first, apply_filter(pauses), pauses, ""
    except (NoPausesError, NoUsableWindowsError) as exc:
        return first, None, pauses, str(exc)


def run_experiment(
    files: list[Path], output: Path, levels: list[int], demand_wav: Path | None = None
) -> None:
    """Сохраняет WAV и метрики обоих методов, включая пропуски VAD."""
    if not files or not levels:
        raise ValueError("Задайте хотя бы одну запись и один уровень SNR")
    levels = list(dict.fromkeys(levels))
    traffic = load_straffic(demand_wav) if demand_wav else None
    rows = []
    missed = Counter()
    for src in files:
        clean, sr = load_wav(str(src))
        if not clean.size or not np.isfinite(clean).all():
            raise ValueError(f"Пустая или повреждённая запись: {src}")
        sample_id = src.stem
        name = f"{sample_id}.wav"
        reference = None
        for kind, level, noise, start in noise_conditions(sample_id, len(clean), levels, traffic):
            scaled_clean, scaled_noise = mix_at_snr(clean, noise, level)
            noisy = scaled_clean + scaled_noise
            case = f"{kind}_snr{level}"
            first, vad, pauses, note = filter_pair(noisy, sr)
            missed[kind, level] += int(vad is None)
            if reference is None:
                reference = write_wav(output / "clean" / name, clean, sr)
            saved_noisy = write_wav(output / "noisy" / case / name, noisy, sr)
            before = snr_db(scaled_clean, noisy)
            pesq_noisy, stoi_noisy = quality_scores(reference, saved_noisy, sr)
            common = {
                "sample_id": sample_id,
                "source": src.name,
                "noise_type": kind,
                "noise_file": demand_wav.name if demand_wav and start is not None else "",
                "noise_start_sample": start,
                "noise_length_samples": len(noise),
                "snr_db_requested": level,
                "pause_count": len(pauses),
                "pause_duration_sec": round(sum(p.n_samples for p in pauses) / sr, 3),
                "input_snr_db_measured": round(before, 3),
                "pesq_noisy": pesq_noisy,
                "stoi_noisy": stoi_noisy,
            }
            for method, enhanced in zip(METHODS, (first, vad)):
                row = {**common, "method": method}
                if enhanced is None:
                    row.update(status="no_usable_vad_pause", notes=note)
                else:
                    saved = write_wav(output / "processed" / case / method / name, enhanced, sr)
                    after = snr_db(scaled_clean, enhanced)
                    pesq_out, stoi_out = quality_scores(reference, saved, sr)
                    row.update(
                        status="ok", output_snr_db_measured=round(after, 3),
                        snr_change_db=round(after - before, 3),
                        pesq_output=pesq_out, stoi_output=stoi_out, notes="",
                    )
                rows.append(row)

    write_csv(output / "metrics.csv", rows[0].keys(), rows)
    summary = [
        {"noise_type": kind, "snr_db": level, "samples": len(files),
         "ok": len(files) - count, "no_usable_vad_pause": count}
        for (kind, level), count in sorted(missed.items())
    ]
    write_csv(output / "vad_summary.csv", summary[0].keys(), summary)
    write_csv(
        output / "transcripts_template.csv",
        ["sample_id", "reference_text", "speaker_id", "has_initial_pause", "notes"],
        ({"sample_id": src.stem} for src in files),
    )


def main() -> None:
    """Разбирает аргументы, проверяет входные файлы и запускает эксперимент."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="каталог с чистыми WAV-записями")
    parser.add_argument("output", type=Path, help="новый или пустой каталог для результатов")
    parser.add_argument(
        "--demand-wav", type=Path,
        help="один канал DEMAND STRAFFIC_16k, например data/STRAFFIC/ch01.wav",
    )
    parser.add_argument(
        "--snr", type=int, nargs="+", default=[0, 5, 10],
        help="уровни SNR в децибелах (по умолчанию 0, 5 и 10)",
    )
    args = parser.parse_args()
    files = sorted(p for p in args.input.rglob("*") if p.suffix.lower() == ".wav" and p.is_file())

    if not files:
        parser.error(f"В каталоге {args.input} и его подкаталогах нет WAV-файлов")
    if args.demand_wav and args.demand_wav.resolve().is_relative_to(args.input.resolve()):
        parser.error("Храните DEMAND отдельно от каталога чистой речи")
    if len({file.stem for file in files}) != len(files):
        parser.error("Имена WAV-файлов без расширения должны быть уникальны во всех подкаталогах")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Укажите новый или пустой каталог для результатов")

    if not args.demand_wav:
        print("Только белый и розовый шум. Для STRAFFIC укажите --demand-wav.")
    try:
        run_experiment(files, args.output, args.snr, args.demand_wav)
    except (OSError, sf.LibsndfileError, ValueError, NoUsableWindowsError) as exc:
        parser.error(str(exc))
    except NotImplementedError as exc:
        parser.error(f"Для эксперимента нужен спектральный фильтр: {exc}")


if __name__ == "__main__":
    main()
