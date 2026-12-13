"""Распознаем чистые, зашумлённые и обработанные WAV одной моделью faster-whisper.
Для расчёта WER нужны эталонные расшифровки (проверенные человеком).
Автоматические расшифровки используются как результаты распознавания.
"""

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


def normalize(text: str) -> list[str]:
    """Приводит текст к списку токенов для сравнения.
    Нормализует символы юникод, переводит текст в нижний регистр,
    заменяет «ё» на «е» и выделяет последовательности букв, цифр
    и знаков подчёркивания.
    """
    text = unicodedata.normalize("NFKC", text).lower().replace("ё", "е")
    return re.findall(r"[\w]+", text, flags=re.UNICODE)


def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    """Возвращает минимальное число словесных правок и число слов в эталоне.
    Динамическое программирование находит минимальную сумму вставок,
    удалений и замен. WER равен этому числу, делённому на длину эталона.
    """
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
    """Загружает эталонные расшифровки из CSV по идентификаторам записей.
    Проверяет наличие столбцов sample_id и reference_text.
    Строки с пустой расшифровкой исключаются из расчёта WER.
    """
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        fields = rows.fieldnames or []
        if "sample_id" not in fields or "reference_text" not in fields:
            raise SystemExit(
                "В CSV с эталонными расшифровками нужны столбцы "
                "sample_id и reference_text"
            )
        refs = {r["sample_id"]: r["reference_text"].strip() for r in rows}
    return {k: v for k, v in refs.items() if v}


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    """Записывает строки в CSV с заданным порядком столбцов."""
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


VARIANTS = ("clean", "noisy", "first_0p5s", "vad_pauses")
QUALITY_FIELDS = ("pesq_noisy", "stoi_noisy", "pesq_output", "stoi_output")
MIX_FIELDS = ("input_snr_db_measured", "noise_file", "noise_start_sample", "noise_length_samples")


def load_metrics(path: Path) -> dict:
    """Индексирует оба метода отдельно для каждой фразы, типа шума и SNR."""
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        return {
            (r["sample_id"], r["noise_type"], r["snr_db_requested"], r["method"]): r
            for r in csv.DictReader(file)
        }


def paired_quality(first: dict, vad: dict) -> dict:
    """Возвращает PESQ и STOI только для двух полных результатов с общей смесью."""
    try:
        values = {
            "noisy": (float(first["pesq_noisy"]), float(first["stoi_noisy"])),
            "first_0p5s": (float(first["pesq_output"]), float(first["stoi_output"])),
            "vad_pauses": (float(vad["pesq_output"]), float(vad["stoi_output"])),
        }
        if values["noisy"] != (float(vad["pesq_noisy"]), float(vad["stoi_noisy"])):
            return {}
    except (KeyError, TypeError, ValueError):
        return {}
    if not all(math.isfinite(x) for pair in values.values() for x in pair):
        return {}
    return values


def matched_samples(index: dict, counts: dict, metrics: dict) -> tuple[list[dict], list[dict]]:
    """Отбирает записи один раз для сводки, прослушивания и анализа расхождений."""
    with_quality = any(
        r.get(k) not in (None, "") for r in metrics.values() for k in QUALITY_FIELDS
    )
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

        for key in keys:
            errors, words = counts[key]
            pesq, stoi = quality.get(key[3], ("", ""))
            rows.append({
                "sample_id": sample,
                "noise_type": noise,
                "snr_db": snr,
                "variant": key[3],
                "word_errors": errors,
                "reference_words": words,
                "wer": round(errors / words, 6),
                "pesq": pesq,
                "stoi": stoi,
            })

        noisy_errors, words = counts[noisy]
        for key in (first, vad):
            delta = counts[key][0] - noisy_errors
            outcome = "improved" if delta < 0 else "worsened" if delta > 0 else "unchanged"
            candidates.append({
                "sample_id": sample,
                "noise_type": noise,
                "snr_db": snr,
                "method": key[3],
                "outcome": outcome,
                "wer_change": round(delta / words, 6),
                "clean_wav": index[clean]["wav"],
                "noisy_wav": index[noisy]["wav"],
                "output_wav": index[key]["wav"],
            })
    return rows, candidates


def summarize(rows: list[dict]) -> list[dict]:
    """Считает WER по всем словам, PESQ и STOI усредняет по тем же записям."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["noise_type"], row["snr_db"], row["variant"]].append(row)

    summary = []
    for (noise, snr, variant), group in sorted(groups.items()):
        errors = sum(r["word_errors"] for r in group)
        words = sum(r["reference_words"] for r in group)
        summary.append({
            "noise_type": noise,
            "snr_db": snr,
            "variant": variant,
            "samples": len(group),
            "word_errors": errors,
            "reference_words": words,
            "wer": round(errors / words, 6),
            "pesq": round(fmean(r["pesq"] for r in group), 4) if group[0]["pesq"] != "" else "",
            "stoi": round(fmean(r["stoi"] for r in group), 4) if group[0]["stoi"] != "" else "",
        })
    return summary


def main() -> None:
    """Распознаёт все варианты записей одной моделью с одинаковыми настройками.
    Всегда сохраняет результаты распознавания. При наличии эталонов
    считает WER, формирует сводку и подбирает примеры для прослушивания.
    Если в таблице есть PESQ и STOI, ищет случаи, когда хотя бы одна из
    этих метрик выросла, а WER ухудшился, и строит до десяти спектрограмм.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "results", type=Path,
        help="каталог с результатами прогона issue3_experiment.py",
    )
    ap.add_argument(
        "--references", type=Path,
        help="CSV с проверенными эталонами. Без него сохраняются только результаты распознавания",
    )
    ap.add_argument(
        "--model", default="small",
        help="имя или путь к модели faster-whisper, общей для всех вариантов",
    )
    ap.add_argument("--language", default="ru", help="код языка записей (по умолчанию ru)")
    ap.add_argument("--device", default="cpu", help="устройство для распознавания (по умолчанию cpu)")
    ap.add_argument(
        "--compute-type", default="int8",
        help="тип вычислений модели (по умолчанию int8)",
    )
    args = ap.parse_args()

    try:
        from faster_whisper import WhisperModel
    except ImportError as e:
        raise SystemExit(
            "Установите faster-whisper командой pip install faster-whisper"
        ) from e

    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
    refs = load_refs(args.references) if args.references else {}
    variants: list[tuple[str, Path, str, str, str]] = []

    for p in sorted((args.results / "clean").glob("*.wav")):
        variants.append((p.stem, p, "clean", "", ""))
    for p in sorted((args.results / "noisy").glob("*/*.wav")):
        cond = p.parent.name
        noise, _, snr = cond.partition("_snr")
        variants.append((p.stem, p, "noisy", noise, snr))
    for p in sorted((args.results / "processed").glob("*/*/*.wav")):
        cond, method = p.parent.parent.name, p.parent.name
        noise, _, snr = cond.partition("_snr")
        variants.append((p.stem, p, method, noise, snr))

    hypotheses = []
    counts = {}
    for sample, path, variant, noise, snr in variants:
        segs, _ = model.transcribe(
            str(path), language=args.language, beam_size=5, vad_filter=False
        )
        text = " ".join(s.text.strip() for s in segs).strip()
        score = ""
        if sample in refs:
            errors, words = word_errors(refs[sample], text)
            counts[sample, noise, snr, variant] = (errors, words)
            score = round(errors / words, 6)

        hypotheses.append({
            "sample_id": sample,
            "variant": variant,
            "noise_type": noise,
            "snr_db": snr,
            "wav": path.as_posix(),
            "hypothesis": text,
            "wer": score,
        })

    args.results.mkdir(parents=True, exist_ok=True)
    fields = list(hypotheses[0]) if hypotheses else [
        "sample_id", "variant", "noise_type", "snr_db", "wav", "hypothesis", "wer",
    ]
    write_csv(args.results / "asr_transcripts.csv", fields, hypotheses)

    if refs:
        write_csv(args.results / "wer.csv", fields, hypotheses)
        hyp_index = {
            (r["sample_id"], r["noise_type"], r["snr_db"], r["variant"]): r
            for r in hypotheses
        }
        metric_index = load_metrics(args.results / "metrics.csv")
        matched, candidates = matched_samples(hyp_index, counts, metric_index)
        scores = ["word_errors", "reference_words", "wer", "pesq", "stoi"]
        write_csv(
            args.results / "paired_metrics.csv",
            ["sample_id", "noise_type", "snr_db", "variant", *scores],
            matched,
        )
        write_csv(
            args.results / "wer_summary.csv",
            ["noise_type", "snr_db", "variant", "samples", *scores],
            summarize(matched),
        )
        write_csv(
            args.results / "listening_candidates.csv",
            ["sample_id", "noise_type", "snr_db", "method", "outcome", "wer_change",
             "clean_wav", "noisy_wav", "output_wav"],
            candidates,
        )

        divergences = []
        for candidate in candidates:
            if candidate["outcome"] != "worsened":
                continue
            sample, noise = candidate["sample_id"], candidate["noise_type"]
            snr, method = candidate["snr_db"], candidate["method"]
            key = (sample, noise, snr, method)
            m = metric_index.get(key, {})
            out = hyp_index[key]
            noisy_h = hyp_index[sample, noise, snr, "noisy"]
            metric_names = [
                k for k in ("pesq", "stoi")
                if m.get(f"{k}_output") and m.get(f"{k}_noisy")
                and float(m[f"{k}_output"]) > float(m[f"{k}_noisy"])
            ]
            if metric_names:
                divergences.append({
                    "sample_id": sample,
                    "noise_type": noise,
                    "snr_db": snr,
                    "method": method,
                    "improved_metrics": ";".join(metric_names),
                    "wer_noisy": noisy_h["wer"],
                    "wer_output": out["wer"],
                    "output_wav": out["wav"],
                })
                if len(divergences) <= 10:
                    import matplotlib.pyplot as plt
                    import soundfile as sf

                    clean_path = args.results / "clean" / f"{sample}.wav"
                    noisy_path = args.results / "noisy" / f"{noise}_snr{snr}" / f"{sample}.wav"
                    out_path = Path(out["wav"])
                    signals = [
                        ("Чистая запись", *sf.read(clean_path)),
                        ("Зашумлённая запись", *sf.read(noisy_path)),
                        ("После шумоподавления", *sf.read(out_path)),
                    ]
                    noise_label = {
                        "white": "белый шум",
                        "pink": "розовый шум",
                        "straffic": "уличный шум DEMAND STRAFFIC",
                    }.get(noise, noise)
                    method_label = {
                        "first_0p5s": "оценка по первым 0,5 с",
                        "vad_pauses": "оценка по паузам VAD",
                    }.get(method, method)

                    fig, axes = plt.subplots(3, 1, figsize=(10, 7), constrained_layout=True)
                    for ax, (label, y, sr) in zip(axes, signals):
                        ax.specgram(y, NFFT=512, Fs=sr, noverlap=384, cmap="magma")
                        ax.set_title(label)
                        ax.set_ylabel("Частота, Гц")
                    axes[-1].set_xlabel("Время, с")
                    fig.suptitle(f"Запись {sample} | {noise_label}, SNR {snr} дБ | {method_label}")
                    fig.savefig(
                        args.results / f"divergence_{sample}_{noise}_{snr}_{method}.png",
                        dpi=140,
                    )
                    plt.close(fig)

        write_csv(
            args.results / "divergence_examples.csv",
            ["sample_id", "noise_type", "snr_db", "method", "improved_metrics",
             "wer_noisy", "wer_output", "output_wav"],
            divergences,
        )
        plots_written = min(10, len(divergences))
        (args.results / "divergence_summary.json").write_text(
            json.dumps({"count": len(divergences), "plots_written": plots_written}, indent=2),
            encoding="utf-8",
        )
        print(f"Полных сравнений по условиям шума — {len(matched) // len(VARIANTS)}.")
        scored = sum(r["wer"] != "" for r in hypotheses)
        print(f"Число вариантов с рассчитанным WER — {scored}. Таблица: {args.results / 'wer.csv'}")
        print(
            f"Случаев, где PESQ или STOI выросли, а WER ухудшился: {len(divergences)}. "
            f"Список сохранён в divergence_examples.csv. Спектрограмм сохранено: {plots_written}."
        )
    else:
        print(
            "Эталонные расшифровки не указаны или пусты. "
            f"Результаты распознавания сохранены в {args.results / 'asr_transcripts.csv'}."
        )


if __name__ == "__main__":
    main()
