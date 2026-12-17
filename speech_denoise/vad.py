"""VAD (Silero) и выбор пауз, пригодных для оценки шума.

Контракт первой версии (README): интервалы передаются в отсчётах входного
сигнала, полуинтервал [start, end). Вход — моно 16 кГц.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .io import TARGET_SR


@dataclass(frozen=True)
class Segment:
    """Полуинтервал [start, end) в отсчётах входного сигнала."""

    start: int
    end: int

    @property
    def n_samples(self) -> int:
        return self.end - self.start

    @property
    def dur(self) -> float:
        """Длина в секундах (формат проекта — 16 кГц)."""
        return self.n_samples / TARGET_SR

    def sec(self, sr: int = TARGET_SR) -> tuple[float, float]:
        """Границы в секундах — для вывода, графиков и отчётов."""
        return (self.start / sr, self.end / sr)

    def as_tuple(self) -> tuple[int, int]:
        return (self.start, self.end)


class NoPausesError(RuntimeError):
    """В записи не нашлось пауз, пригодных для оценки шума."""


_SILERO_MODEL = None


def _silero_model():
    """Загружает модель Silero один раз на процесс, а не при каждом вызове."""
    global _SILERO_MODEL
    if _SILERO_MODEL is None:
        from silero_vad import load_silero_vad

        _SILERO_MODEL = load_silero_vad(onnx=True)
    return _SILERO_MODEL


def speech_segments(audio: np.ndarray, sr: int = TARGET_SR) -> list[Segment]:
    """Интервалы речи по Silero VAD — в отсчётах входного сигнала."""
    import torch
    from silero_vad import get_speech_timestamps

    ts = get_speech_timestamps(
        torch.from_numpy(audio.astype(np.float32)),
        _silero_model(),
        sampling_rate=sr,
        return_seconds=True,
    )
    return [Segment(int(t["start"] * sr), int(t["end"] * sr)) for t in ts]


def noise_pauses(
    audio: np.ndarray,
    sr: int = TARGET_SR,
    speech: list[Segment] | None = None,
    min_pause: float = 0.25,
    margin: float = 0.15,
    min_total: float = 0.4,
) -> list[Segment]:
    """Паузы между участками речи — кандидаты для оценки шума (issue #2).

    Логика: берём всё, что не речь (включая тишину в начале и конце записи),
    отступаем `margin` секунд от границ речи, чтобы не захватывать её «хвосты»,
    и оставляем куски не короче `min_pause` секунд. Пороги заданы в секундах,
    на выходе — отсчёты [start, end).

    Если суммарно пауз меньше `min_total` секунд — NoPausesError: шум по таким
    паузам оценить нельзя (CLI сообщает об этом явно, а не падает молча).
    """
    if speech is None:
        speech = speech_segments(audio, sr)

    n = len(audio)
    margin_i = int(round(margin * sr))
    min_pause_i = int(round(min_pause * sr))
    min_total_i = int(round(min_total * sr))

    gaps: list[tuple[int, int]] = []
    prev = 0
    for s in speech:
        gaps.append((prev, s.start))
        prev = s.end
    gaps.append((prev, n))

    pauses = []
    for a, b in gaps:
        a, b = a + margin_i, b - margin_i
        if b - a >= min_pause_i:
            pauses.append(Segment(a, b))

    total = sum(p.n_samples for p in pauses)
    if total < min_total_i:
        raise NoPausesError(
            f"подходящих пауз меньше {min_total:.1f} с (найдено {total / sr:.2f} с) — "
            "оценить шум по этой записи нельзя"
        )
    return pauses
