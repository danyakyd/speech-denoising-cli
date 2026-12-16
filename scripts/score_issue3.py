"""Распознавание всех версий WAV одной моделью и сравнение с проверенными эталонами."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from scripts.issue3_common import METHODS, VARIANTS, write_csv

QUALITY = ("pesq", "stoi")
QUALITY_FIELDS = ("pesq_noisy", "stoi_noisy", "pesq_output", "stoi_output")
MIX_FIELDS = ("input_snr_db_measured", "noise_file", "noise_start_sample", "noise_length_samples")
CONDITION = ("noise_type", "snr_db")
SCORES = ("word_errors", "reference_words", "wer", *QUALITY)
MAX_PLOTS = 10


def normalize(text: str) -> list[str]:
    """Применяет одинаковую нормализацию к гипотезе и эталону."""
    text = unicodedata.normalize("NFKC", text).lower().replace("ё", "е")
    return re.findall(r"\w+", text)


def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    """Число вставок, удалений и замен по Левенштейну и длина эталона в словах."""
    ref, hyp = normalize(reference), normalize(hypothesis)
    if not ref:
        raise ValueError("Поле reference_text должно содержать хотя бы одно слово")

    prev = list(range(len(hyp) + 1))
    for i, rw in enumerate(ref, 1):
        cur = [i]
        for j, hw in enumerate(hyp, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (rw != hw)))
        prev = cur
    return prev[-1], len(ref)


def load_refs(path: Path) -> dict[str, str]:
    """Проверяет CSV до загрузки модели. Пустые расшифровки не участвуют в WER."""
    refs = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        if not {"sample_id", "reference_text"}.issubset(rows.fieldnames or []):
            raise ValueError("В CSV нужны столбцы sample_id и reference_text")
        for row in rows:
            sample = (row["sample_id"] or "").strip()
            text = row["reference_text"]
            if not sample or sample in refs:
                raise ValueError(f"Строка {rows.line_num}: пустой или повторный sample_id '{sample}'")
            if text is None or None in row or (text.strip() and not normalize(text)):
                raise ValueError(f"Строка {rows.line_num}: проверьте CSV и поле reference_text")
            refs[sample] = text.strip()
    return {sample: text for sample, text in refs.items() if text}


def load_metrics(path: Path) -> dict:
    """Индексирует измерения по фразе, шуму, SNR и методу."""
    if not path.exists():
        return {}
    metrics = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        fields = ("sample_id", "noise_type", "snr_db_requested", "method")
        if not {*fields, "status"}.issubset(rows.fieldnames or []):
            raise ValueError(f"В {path} отсутствуют обязательные столбцы")
        for row in rows:
            key = tuple(row[k] for k in fields)
            if key in metrics:
                raise ValueError(f"Повторное измерение в {path}: {key}")
            metrics[key] = row
    return metrics


def paired_quality(first: dict, vad: dict) -> dict:
    """Проверяет, что обе пары оценок получены для одной смеси."""
    def scores(row, suffix):
        return tuple(float(row[f"{metric}_{suffix}"]) for metric in QUALITY)

    try:
        values = {"noisy": scores(first, "noisy")}
        if values["noisy"] != scores(vad, "noisy"):
            return {}
        for method, row in zip(METHODS, (first, vad)):
            values[method] = scores(row, "output")
    except (KeyError, TypeError, ValueError):
        return {}
    return values if all(math.isfinite(x) for pair in values.values() for x in pair) else {}


def matched_samples(index: dict, counts: dict, metrics: dict) -> tuple[list[dict], list[dict]]:
    """Один отбор полных четвёрок для всех отчётов и примеров."""
    with_quality = any(row.get(k) for row in metrics.values() for k in QUALITY_FIELDS)
    if not with_quality:
        print("Нет PESQ/STOI. Сводка содержит только WER.")

    rows, candidates = [], []
    for sample, noise, snr, variant in sorted(counts):
        if variant != "noisy":
            continue
        clean = (sample, "", "", "clean")
        noisy, first, vad = [(sample, noise, snr, method) for method in VARIANTS[1:]]
        keys = (clean, noisy, first, vad)
        if not all(key in counts and key in index for key in keys):
            continue
        if metrics:
            if any(metrics.get(k, {}).get("status") != "ok" for k in (first, vad)):
                continue
            if any(metrics[first].get(k) != metrics[vad].get(k) for k in MIX_FIELDS):
                continue
        quality = paired_quality(metrics[first], metrics[vad]) if with_quality else {}
        if with_quality and not quality:
            continue

        case = {"sample_id": sample, "noise_type": noise, "snr_db": snr}
        noisy_errors, words = counts[noisy]
        if any(counts[key][1] != words for key in keys):
            continue
        for key in keys:
            method = key[3]
            errors, _ = counts[key]
            wer = round(errors / words, 6)
            pesq, stoi = quality.get(method, ("", ""))
            rows.append({
                **case, "variant": method, "word_errors": errors, "reference_words": words,
                "wer": wer, "pesq": pesq, "stoi": stoi,
            })
            if method not in METHODS:
                continue
            delta = errors - noisy_errors
            improved = [
                name for name, old, new in zip(QUALITY, quality.get("noisy", ()), (pesq, stoi))
                if new > old
            ]
            candidates.append({
                **case, "method": method,
                "outcome": "improved" if delta < 0 else "worsened" if delta > 0 else "unchanged",
                "wer_change": round(delta / words, 6),
                "clean_wav": index[clean]["wav"], "noisy_wav": index[noisy]["wav"],
                "output_wav": index[key]["wav"], "improved_metrics": ";".join(improved),
                "wer_noisy": round(noisy_errors / words, 6), "wer_output": wer,
            })
    return rows, candidates


def summarize(rows: list[dict]) -> list[dict]:
    """WER считается по сумме слов, PESQ и STOI усредняются по тем же записям."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["noise_type"], int(row["snr_db"]), row["variant"]].append(row)

    summary = []
    for (noise, snr, variant), group in sorted(groups.items()):
        errors = sum(r["word_errors"] for r in group)
        words = sum(r["reference_words"] for r in group)
        summary.append({
            "noise_type": noise, "snr_db": str(snr), "variant": variant, "samples": len(group),
            "word_errors": errors, "reference_words": words, "wer": round(errors / words, 6),
            "pesq": round(fmean(r["pesq"] for r in group), 4) if group[0]["pesq"] != "" else "",
            "stoi": round(fmean(r["stoi"] for r in group), 4) if group[0]["stoi"] != "" else "",
        })
    return summary


def plot_example(output: Path, row: dict) -> None:
    """Показывает три спектрограммы с общей шкалой интенсивности."""
    import matplotlib.pyplot as plt
    import numpy as np
    import soundfile as sf

    sample, noise, snr, method = (row[k] for k in ("sample_id", *CONDITION, "method"))
    noise_label = {"white": "белый шум", "pink": "розовый шум", "straffic": "DEMAND STRAFFIC"}
    method_label = {"first_0p5s": "первые 0,5 с", "vad_pauses": "паузы VAD"}
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), constrained_layout=True, sharex=True)
    try:
        labels = ("Чистая запись", "Зашумлённая запись", "После шумоподавления")
        for ax, label, key in zip(axes, labels, ("clean_wav", "noisy_wav", "output_wav")):
            audio, sr = sf.read(row[key])
            # Нулевая энергия во время паузы даёт −∞ дБ.
            with np.errstate(divide="ignore"):
                ax.specgram(audio, NFFT=512, Fs=sr, noverlap=384, cmap="magma")
            ax.set(title=label, ylabel="Частота, Гц")
        peak = max(ax.images[0].get_clim()[1] for ax in axes)
        for ax in axes:
            ax.images[0].set_clim(peak - 80, peak)
        axes[-1].set_xlabel("Время, с")
        fig.suptitle(f"Запись {sample} | {noise_label.get(noise, noise)}, SNR {snr} дБ | "
                     f"{method_label[method]}")
        fig.savefig(output / f"divergence_{sample}_{noise}_{snr}_{method}.png", dpi=140)
    finally:
        plt.close(fig)


def write_reports(output: Path, rows: list[dict], candidates: list[dict]) -> None:
    """Записывает сводку и выбирает случаи, когда рост PESQ/STOI сопровождается ростом WER."""
    case = ["sample_id", *CONDITION]
    write_csv(output / "paired_metrics.csv", [*case, "variant", *SCORES], rows)
    write_csv(output / "wer_summary.csv", [*CONDITION, "variant", "samples", *SCORES], summarize(rows))
    write_csv(
        output / "listening_candidates.csv",
        [*case, "method", "outcome", "wer_change", "clean_wav", "noisy_wav", "output_wav"],
        candidates,
    )
    divergences = [c for c in candidates if c["outcome"] == "worsened" and c["improved_metrics"]]
    write_csv(
        output / "divergence_examples.csv",
        [*case, "method", "improved_metrics", "wer_noisy", "wer_output", "output_wav"],
        divergences,
    )
    examples = divergences[:MAX_PLOTS]
    for example in examples:
        plot_example(output, example)
    stats = {"count": len(divergences), "plots_written": len(examples)}
    (output / "divergence_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Полных сравнений — {len(rows) // len(VARIANTS)}. Расхождений — {len(divergences)}. "
          f"Спектрограмм — {len(examples)}.")


def recordings(results: Path) -> dict:
    """Находит WAV каждого варианта, включая записи без результата VAD."""
    paths = {(p.stem, "", "", "clean"): p for p in sorted(results.glob("clean/*.wav"))}
    for pattern in ("noisy/*/*.wav", "processed/*/*/*.wav"):
        for path in sorted(results.glob(pattern)):
            folder, condition, *_ = path.relative_to(results).parts
            variant = "noisy" if folder == "noisy" else path.parent.name
            match = re.fullmatch(r"(.+)_snr(-?\d+)", condition)
            if match and (folder == "noisy" or variant in METHODS):
                noise, snr = match.groups()
                paths[path.stem, noise, snr, variant] = path
    return paths


def main() -> None:
    """Распознаёт каждую версию один раз с одинаковыми настройками."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="каталог прогона issue3_experiment.py")
    parser.add_argument("--references", type=Path, help="CSV с проверенными эталонами для WER")
    parser.add_argument("--model", default="small", help="имя или путь к модели faster-whisper")
    parser.add_argument("--language", default="ru", help="код языка записей (по умолчанию ru)")
    parser.add_argument("--device", default="cpu", help="устройство для распознавания")
    parser.add_argument("--compute-type", default="int8", help="тип вычислений модели")
    args = parser.parse_args()
    output = args.results
    paths = recordings(output)
    if not paths:
        parser.error(f"В каталоге {output} нет WAV эксперимента")
    try:
        refs = load_refs(args.references) if args.references else {}
        metrics = load_metrics(output / "metrics.csv") if refs else {}
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    if refs and not any(k[0] in refs for k in paths):
        parser.error("Ни один sample_id с эталоном не совпадает с записями эксперимента")
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        parser.error("Установите faster-whisper командой pip install faster-whisper")

    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
    index, counts = {}, {}
    for key, path in paths.items():
        sample, noise, snr, variant = key
        segments, _ = model.transcribe(str(path), language=args.language, beam_size=5, vad_filter=False)
        text = " ".join(s.text.strip() for s in segments).strip()
        row = {
            "sample_id": sample, "variant": variant, "noise_type": noise, "snr_db": snr,
            "wav": path.as_posix(), "hypothesis": text, "wer": "",
        }
        if sample in refs:
            errors, words = word_errors(refs[sample], text)
            counts[key] = errors, words
            row.update(wer=round(errors / words, 6), word_errors=errors, reference_words=words)
        index[key] = row

    fields = ["sample_id", "variant", *CONDITION, "wav", "hypothesis", "wer"]
    write_csv(output / "asr_transcripts.csv", fields, index.values())
    if not counts:
        print(f"Нет эталонов. Гипотезы сохранены в {output / 'asr_transcripts.csv'}.")
        return
    scored = (index[key] for key in counts)
    write_csv(output / "wer.csv", [*fields, "word_errors", "reference_words"], scored)
    print(f"Вариантов с WER — {len(counts)}. Таблица {output / 'wer.csv'}")
    write_reports(output, *matched_samples(index, counts, metrics))


if __name__ == "__main__":
    main()
