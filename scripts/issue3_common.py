"""Общие имена вариантов и формат CSV эксперимента."""

import csv
from collections.abc import Iterable
from pathlib import Path

METHODS = ("first_0p5s", "vad_pauses")
VARIANTS = ("clean", "noisy", *METHODS)


def write_csv(path: Path, fields: Iterable[str], rows: Iterable[dict]) -> None:
    """Сохраняет выбранные столбцы, включая заголовок пустого отчёта."""
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
