"""Визуализация разметки: форма волны + участки речи и пауз."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .vad import Segment


def plot_segments(
    audio: np.ndarray,
    sr: int,
    speech: list[Segment],
    pauses: list[Segment],
    out_path: str | None = None,
):
    """Рисует сигнал с подсветкой речи (синий) и пауз-кандидатов (красный).

    Возвращает matplotlib-фигуру (для Streamlit); если задан out_path —
    дополнительно сохраняет картинку в файл (для CLI и отчётов).
    """
    t = np.arange(len(audio)) / sr
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(t, audio, lw=0.3, color="#4477aa")
    for s in speech:
        a, b = s.sec(sr)
        ax.axvspan(a, b, color="#4477aa", alpha=0.25, label="речь")
    for p in pauses:
        a, b = p.sec(sr)
        ax.axvspan(a, b, color="#ee6677", alpha=0.3, label="пауза (оценка шума)")
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), loc="upper right", fontsize=8)
    ax.set_xlabel("время, с")
    ax.set_ylabel("амплитуда")
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150)
    return fig
