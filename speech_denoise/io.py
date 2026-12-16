"""Чтение и запись WAV. Формат проекта: моно 16 кГц, float32."""

from __future__ import annotations

from math import gcd
from pathlib import Path
from typing import Literal, overload

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 16_000


def load_wav(path: str | Path, *, strict: bool = False) -> tuple[np.ndarray, int]:
    """Приводит запись к моно 16 кГц. В строгом режиме требует этот формат на входе."""
    with sf.SoundFile(path) as wav:
        sr = wav.samplerate
        if strict and (wav.format not in ("WAV", "WAVEX") or wav.channels != 1 or sr != TARGET_SR):
            raise ValueError(f"Ожидается монофайл WAV 16 кГц: {path}")
        audio = wav.read(dtype="float32")

    if strict and (not audio.size or not np.isfinite(audio).all()):
        raise ValueError(f"Пустая или повреждённая запись: {path}")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != TARGET_SR:
        g = gcd(TARGET_SR, sr)
        audio = resample_poly(audio, TARGET_SR // g, sr // g).astype(np.float32)
    return audio, TARGET_SR


@overload
def save_wav(
    path: str | Path, audio: np.ndarray, sr: int = TARGET_SR, *, read_back: Literal[False] = False
) -> None: ...


@overload
def save_wav(
    path: str | Path, audio: np.ndarray, sr: int = TARGET_SR, *, read_back: Literal[True]
) -> np.ndarray: ...


def save_wav(
    path: str | Path, audio: np.ndarray, sr: int = TARGET_SR, *, read_back: bool = False
) -> np.ndarray | None:
    """В режиме read_back создаёт каталоги и возвращает отсчёты сохранённого WAV."""
    if read_back:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, sr)
    return sf.read(path, dtype="float32")[0] if read_back else None
