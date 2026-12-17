#!/usr/bin/env python3
"""Точка входа первой версии (issue #4):

    python denoise.py input.wav -o output.wav

Вход и выход — моно WAV 16 кГц, длительность не меняется.
Способ оценки шума: vad (паузы от VAD, по умолчанию) или first (первые 0,5 с).
"""

import argparse

from speech_denoise.cli import run_denoise


def main() -> int:
    p = argparse.ArgumentParser(prog="denoise.py", description=__doc__)
    p.add_argument("file", help="входной WAV")
    p.add_argument("-o", "--out", required=True, help="выходной WAV")
    p.add_argument("--noise-window", choices=["vad", "first"], default="vad",
                   help="где оценивать шум: паузы VAD или первые 0,5 с")

    p.add_argument(
        "--strength",
        type=float,
        default=1.0,
        help="сила спектрального вычитания (>= 0, по умолчанию 1)",
    )

    args = p.parse_args()

    return run_denoise(
        args.file,
        args.out,
        noise_window=args.noise_window,
        strength=args.strength,
    )

if __name__ == "__main__":
    raise SystemExit(main())
