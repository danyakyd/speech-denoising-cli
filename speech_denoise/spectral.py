""""

Контракт (README): функция получает сигнал (моно 16 кГц), частоту и интервалы
без речи в отсчётах [start, end). Спектр шума оценивается по окнам STFT,
целиком лежащим внутри переданных интервалов. Выход — сигнал той же длины,
что и вход. Если пригодных окон нет — ошибка с понятным сообщением.
"""

from __future__ import annotations
from numbers import Integral
import numpy as np
from scipy.signal import istft, stft

from .io import TARGET_SR
from .vad import Segment

# Размер окна 32 мс при частоте 16кГЦ
_FRAME_SIZE = 512
# Шаг между окнами: 8 мс. Соседние окна перекрываются на 75%
_HOP_SIZE = 128
# Минимальная доля исходной амплитуды каждой частоты после вычитания шума
_SPECTRAL_FLOOR = 0.02

class NoUsableWindowsError(RuntimeError):
    """В переданных интервалах нет ни одного пригодного окна STFT."""


def spectral_subtraction(
    audio: np.ndarray,
    sr: int,
    noise_intervals: list[Segment],
    strength: float = 1.0,
    *,
    suppress_residual: bool = False,
) -> np.ndarray:
    """ Возвращает очищенный моносигнал исходной длины"""
    if sr != TARGET_SR:
        raise ValueError("фильтр ожидает частоту 16000 Гц")

    if not np.isrealobj(audio):
        raise ValueError("аудиосигнал должен содержать вещественные отсчёты")

    audio = np.asarray(audio, dtype=np.float64)

    if audio.ndim != 1 or audio.size == 0:
        raise ValueError("фильтр ожидает непустой моносигнал")

    if not np.isfinite(audio).all():
        raise ValueError("аудиосигнал содержит NaN или бесконечность")

    if not np.isfinite(strength) or strength < 0:
        raise ValueError("strength должен быть конечным числом >= 0")

    spans = []

    for interval in noise_intervals:
        start, end = interval.start, interval.end

        if not isinstance(start, Integral) or not isinstance(end, Integral):
            raise ValueError("границы пауз должны быть целыми отсчётами")

        if not 0 <= start < end <= audio.size:
            raise ValueError("интервал паузы должен лежать внутри аудиосигнала")

        spans.append((int(start), int(end)))

    merged = []

    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (
                merged[-1][0],
                max(merged[-1][1], end),
            )
        else:
            merged.append((start, end))

    noise_sum = np.zeros(_FRAME_SIZE // 2 + 1, dtype=np.float64)
    noise_frames = 0

    for start, end in merged:
        if end - start < _FRAME_SIZE:
            continue

        _, _, noise_stft = stft(
            audio[start:end],
            fs=sr,
            window="hann",
            nperseg=_FRAME_SIZE,
            noverlap=_FRAME_SIZE - _HOP_SIZE,
            boundary=None,
            padded=False,
        )

        noise_sum += np.abs(noise_stft).sum(axis=1)
        noise_frames += noise_stft.shape[1]

    if noise_frames == 0:
        raise NoUsableWindowsError(
            "в паузах нет полного окна для оценки шума "
            f"(нужно не менее {_FRAME_SIZE} отсчётов)"
        )

    noise_profile = noise_sum / noise_frames

    _, _, spectrum = stft(
        audio,
        fs=sr,
        window="hann",
        nperseg=_FRAME_SIZE,
        noverlap=_FRAME_SIZE - _HOP_SIZE,
        boundary="zeros",
        padded=True,
    )

    magnitude = np.abs(spectrum)

    cleaned_magnitude = np.maximum(
        magnitude - strength * noise_profile[:, np.newaxis],
        _SPECTRAL_FLOOR * magnitude,
    )

    gain = np.divide(
        cleaned_magnitude,
        magnitude,
        out=np.zeros_like(magnitude),
        where=magnitude > 0,
    )

    if suppress_residual and strength > 0:
        # Сглаживаем мощность по 3 частотным полосам и 7 соседним кадрам.
        # Для шума с рэлеевской амплитудой E[A²] ≈ 4/π · E[A]².
        from scipy.ndimage import uniform_filter

        local_power = uniform_filter(magnitude ** 2, size=(3, 7))
        noise_power = uniform_filter(noise_profile ** 2, size=3) * (4 / np.pi)
        fraction = noise_power[:, None] / np.maximum(local_power, 1e-15)
        gain *= np.clip(1 - strength * fraction, 0.18, 1)

    _, cleaned = istft(
        spectrum * gain,
        fs=sr,
        window="hann",
        nperseg=_FRAME_SIZE,
        noverlap=_FRAME_SIZE - _HOP_SIZE,
        boundary=True,
    )

    return cleaned[:audio.size].astype(np.float32)
