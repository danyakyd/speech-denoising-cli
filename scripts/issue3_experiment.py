"""Сравниваем два способа оценки шума при спектральном вычитании."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import warnings
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import soundfile as sf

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
    """Генерирует n отсчётов белого или розового шума.

    Для розового шума ослабляет высокие частоты в спектре белого шума
    и восстанавливает сигнал обратным преобразованием Фурье.
    """
    x = rng.standard_normal(n)
    if kind == "white":
        return x.astype(np.float32)
    if kind != "pink":
        raise ValueError(f"Неизвестный тип шума: {kind}")

    spec = np.fft.rfft(x)
    freq = np.fft.rfftfreq(n)
    spec[1:] /= np.sqrt(np.maximum(freq[1:], 1.0 / n))
    spec[0] = 0
    y = np.fft.irfft(spec, n=n)
    return y.astype(np.float32)


def mix_at_snr(
    clean: np.ndarray, noise: np.ndarray, snr_db: float
) -> tuple[np.ndarray, np.ndarray]:
    """Подбирает амплитуду шума для заданного SNR в децибелах.
    При необходимости ослабляет оба сигнала одинаково, чтобы пиковая
    амплитуда их суммы не превышала 0,98. Возвращает речь и шум отдельно.
    """
    speech_rms = float(np.sqrt(np.mean(clean.astype(np.float64) ** 2)))
    noise_rms = float(np.sqrt(np.mean(noise.astype(np.float64) ** 2)))
    if noise_rms < 1e-12 or speech_rms < 1e-12:
        raise ValueError("Нельзя задать SNR: сигнал речи или шума практически равен нулю")
    noise = noise * (speech_rms / (10 ** (snr_db / 20)) / noise_rms)
    peak = float(np.max(np.abs(clean + noise)))
    scale = min(1.0, 0.98 / max(peak, 1e-12))
    return (clean * scale).astype(np.float32), (noise * scale).astype(np.float32)


def snr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Считает отношение мощности эталона к мощности ошибки в децибелах.
    Ошибка — это разность между чистым эталоном и сравниваемым сигналом.
    После шумоподавления она включает остаточный шум и искажения речи.
    """
    err = reference - estimate
    p = float(np.mean(reference.astype(np.float64) ** 2))
    q = float(np.mean(err.astype(np.float64) ** 2))
    return 10 * math.log10(max(p, 1e-15) / max(q, 1e-15))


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
        return spectral_subtraction(noisy.copy(), sr, intervals)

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
    """Проводит эксперимент для каждой записи, типа шума и уровня SNR.
    Применяет один фильтр с двумя способами оценки шума: по первым
    0.5 секунды и по паузам, которые нашёл VAD. Сохраняет WAV,
    таблицу метрик и шаблон для эталонных расшифровок. Если пригодных
    пауз нет, фиксирует причину в таблице и пропускает обработку по VAD.
    """
    traffic = load_straffic(demand_wav) if demand_wav else None
    rows = []
    for src in files:
        clean, sr = load_wav(str(src))
        sample_id = src.stem
        reference = None
        for kind, level, noise, start in noise_conditions(sample_id, len(clean), levels, traffic):
            scaled_clean, scaled_noise = mix_at_snr(clean, noise, level)
            noisy = scaled_clean + scaled_noise
            case = f"{kind}_snr{level}"
            first, vad, pauses, pause_note = filter_pair(noisy, sr)
            if reference is None:
                reference = write_wav(output / "clean" / f"{sample_id}.wav", clean, sr)
            saved_noisy = write_wav(output / "noisy" / case / f"{sample_id}.wav", noisy, sr)
            before = snr_db(scaled_clean, noisy)
            pesq_noisy, stoi_noisy = quality_scores(reference, saved_noisy, sr)

            for method, enhanced in (("first_0p5s", first), ("vad_pauses", vad)):
                after = pesq_out = stoi_out = ""
                if enhanced is not None:
                    if len(enhanced) != len(noisy):
                        raise ValueError(f"Фильтр изменил длину записи {sample_id}")
                    target = output / "processed" / case / method / f"{sample_id}.wav"
                    saved_output = write_wav(target, enhanced, sr)
                    after = snr_db(scaled_clean, enhanced)
                    pesq_out, stoi_out = quality_scores(reference, saved_output, sr)

                rows.append({
                    "sample_id": sample_id,
                    "source": src.name,
                    "noise_type": kind,
                    "noise_file": demand_wav.name if demand_wav and start is not None else "",
                    "noise_start_sample": start,
                    "noise_length_samples": len(noise),
                    "snr_db_requested": level,
                    "method": method,
                    "status": "ok" if enhanced is not None else "no_usable_vad_pause",
                    "pause_count": len(pauses),
                    "pause_duration_sec": round(sum(p.n_samples for p in pauses) / sr, 3),
                    "input_snr_db_measured": round(before, 3),
                    "output_snr_db_measured": round(after, 3) if after != "" else "",
                    "snr_change_db": round(after - before, 3) if after != "" else "",
                    "pesq_noisy": pesq_noisy,
                    "stoi_noisy": stoi_noisy,
                    "pesq_output": pesq_out,
                    "stoi_output": stoi_out,
                    "notes": "" if enhanced is not None else pause_note,
                })

    with (output / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    missed = Counter(
        (r["noise_type"], r["snr_db_requested"])
        for r in rows if r["status"] == "no_usable_vad_pause"
    )
    with (output / "vad_summary.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["noise_type", "snr_db", "samples", "ok", "no_usable_vad_pause"])
        for kind, level in sorted({(r["noise_type"], r["snr_db_requested"]) for r in rows}):
            count = missed[kind, level]
            writer.writerow([kind, level, len(files), len(files) - count, count])

    with (output / "transcripts_template.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["sample_id", "reference_text", "speaker_id", "has_initial_pause", "notes"])
        writer.writerows((src.stem, "", "", "", "") for src in files)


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
    levels = list(dict.fromkeys(args.snr))
    files = sorted(args.input.rglob("*.wav"))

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
        run_experiment(files, args.output, levels, args.demand_wav)
    except (OSError, sf.LibsndfileError, ValueError, NoUsableWindowsError) as exc:
        parser.error(str(exc))
    except NotImplementedError as exc:
        parser.exit(
            2,
            f"Для эксперимента нужен спектральный фильтр: {exc}\n",
        )


if __name__ == "__main__":
    main()
