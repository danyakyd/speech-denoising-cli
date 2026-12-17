"""CLI проекта. Запуск: python -m speech_denoise.cli <команда> …

Публичная точка входа первой версии — denoise.py в корне репозитория.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import __version__
from .io import load_wav, save_wav
from .vad import NoPausesError, Segment, noise_pauses, speech_segments


def fail(msg: str) -> None:
    """Печатает понятную ошибку и завершает работу (issue #4)."""
    print(f"ОШИБКА: {msg}", file=sys.stderr)
    raise SystemExit(2)


def read_input(file: str):
    """Читает входной WAV, превращая любые проблемы в понятные сообщения."""
    if not os.path.exists(file):
        fail(f"файл не найден: {file}")
    if os.path.isdir(file):
        fail(f"это каталог, а не аудиофайл: {file}")
    try:
        return load_wav(file)
    except Exception as e:  # LibsndfileError и другие проблемы формата
        fail(f"не удалось прочитать {file} как аудио ({e}). "
             "Формат первой версии — моно WAV 16 кГц")


def first_window(audio, sr: int, seconds: float = 0.5) -> list[Segment]:
    """Базовый способ оценки шума (issue #3): первые `seconds` секунд записи."""
    return [Segment(0, min(int(seconds * sr), len(audio)))]


def run_denoise(
    file: str,
    out: str,
    noise_window: str = "vad",
    strength: float = 1.0,
) -> int:
    """Полный конвейер: чтение → интервалы шума → фильтр → запись (issue #4)."""
    audio, sr = read_input(file)

    if noise_window == "vad":
        try:
            intervals = noise_pauses(audio, sr)
        except NoPausesError as e:
            fail(f"{e}. Можно запустить с --noise-window first — оценка по первым 0,5 с")
    else:
        intervals = first_window(audio, sr)
    print(f"Оценка шума ({noise_window}): {len(intervals)} интервал(ов), "
          f"{sum(s.n_samples for s in intervals) / sr:.2f} с")

    from .spectral import NoUsableWindowsError, spectral_subtraction

    try:
        cleaned = spectral_subtraction(
            audio,
            sr,
            intervals,
            strength=strength,
        )
    except (NoUsableWindowsError, ValueError) as e:
        fail(str(e))

    if len(cleaned) != len(audio):
        fail("фильтр вернул сигнал другой длины — нарушен контракт первой версии")
    save_wav(out, cleaned, sr)
    print(f"Готово: {out} ({len(cleaned) / sr:.2f} с)")
    return 0


def cmd_vad(args: argparse.Namespace) -> int:
    """Разметить речь и паузы: таблица, опционально JSON и график (issue #2)."""
    audio, sr = read_input(args.file)
    speech = speech_segments(audio, sr)
    try:
        pauses = noise_pauses(audio, sr, speech=speech)
    except NoPausesError as e:
        pauses = []
        print(f"ВНИМАНИЕ: {e}", file=sys.stderr)

    result = {
        "file": args.file,
        "sr": sr,
        "duration_sec": round(len(audio) / sr, 3),
        "speech": [s.as_tuple() for s in speech],        # отсчёты [start, end)
        "noise_pauses": [p.as_tuple() for p in pauses],  # отсчёты [start, end)
        "speech_sec": [[round(v, 3) for v in s.sec(sr)] for s in speech],
        "noise_pauses_sec": [[round(v, 3) for v in p.sec(sr)] for p in pauses],
    }
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"Разметка: {args.json}")
    if args.plot:
        from .plot import plot_segments

        plot_segments(audio, sr, speech, pauses, args.plot)
        print(f"График:   {args.plot}")

    print(f"Файл: {args.file}, {result['duration_sec']} c, {sr} Гц")
    print(f"Речь: {len(speech)} участк(ов), "
          f"суммарно {sum(s.dur for s in speech):.2f} c")
    for s in speech:
        a, b = s.sec(sr)
        print(f"  речь   {s.start:>8}–{s.end:>8} отсч.  ({a:6.2f}–{b:6.2f} с)")
    for p in pauses:
        a, b = p.sec(sr)
        print(f"  пауза  {p.start:>8}–{p.end:>8} отсч.  ({a:6.2f}–{b:6.2f} с)")
    if not pauses:
        print("  пауз для оценки шума не найдено")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="speech_denoise",
        description="Шумоподавление речи: VAD, оценка шума по паузам, обработка.",
    )
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    v = sub.add_parser("vad", help="разметить речь и паузы (JSON, график)")
    v.add_argument("file", help="входной WAV")
    v.add_argument("--json", help="куда сохранить разметку (JSON)")
    v.add_argument("--plot", help="куда сохранить график (PNG)")
    v.set_defaults(func=cmd_vad)

    d = sub.add_parser("denoise", help="полный конвейер: входной WAV → обработанный WAV")
    d.add_argument("file", help="входной WAV")
    d.add_argument("-o", "--out", required=True, help="куда сохранить результат (WAV)")
    d.add_argument("--noise-window", choices=["vad", "first"], default="vad",
                   help="где оценивать шум: паузы VAD или первые 0,5 с")

    d.add_argument(
        "--strength",
        type=float,
        default=1.0,
        help="сила спектрального вычитания (>= 0, по умолчанию 1)",
    )

    d.set_defaults(
        func=lambda a: run_denoise(
            a.file,
            a.out,
            noise_window=a.noise_window,
            strength=a.strength,
        )
    )

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
