#!/usr/bin/env python3
"""Забирает N русских фраз из FLEURS (ru_ru) через стриминг Hugging Face.

Скачиваются только фразы длиной от MIN_S до MAX_S секунд — весь корпус
на диск не пишется. Результат: wav/*.wav + manifest.json рядом со скриптом.

Запуск:  python fetch_fleurs.py
Зависимости: pip install datasets soundfile
"""

import io
import json
from pathlib import Path

from datasets import Audio, load_dataset
import soundfile as sf

N, MIN_S, MAX_S = 20, 3, 30        # сколько фраз и какой длины (секунды)
BASE = Path(__file__).resolve().parent
WAV_DIR = BASE / "wav"

# Атрибуция обязательна: FLEURS распространяется по CC BY 4.0
SOURCE = {
    "dataset": "google/fleurs, конфигурация ru_ru, сплит test",
    "url": "https://huggingface.co/datasets/google/fleurs",
    "license": "CC BY 4.0",
    "paper": "https://arxiv.org/abs/2205.12446",
}


def main() -> None:
    WAV_DIR.mkdir(exist_ok=True)
    ds = load_dataset("google/fleurs", "ru_ru", split="test", streaming=True)
    # без декодирования через datasets: берём сырые байты и декодируем soundfile
    ds = ds.cast_column("audio", Audio(decode=False))

    manifest = []
    kept = 0
    for item in ds:
        if kept >= N:
            break
        try:
            raw = item["audio"]
            blob = io.BytesIO(raw["bytes"]) if raw.get("bytes") else Path(raw["path"])
            audio, sr = sf.read(blob, dtype="float32")
        except Exception:  # битый файл в стриме — пропускаем
            continue
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        dur = len(audio) / sr
        if not (MIN_S <= dur <= MAX_S):
            continue

        name = f"{item['id']:04d}.wav"
        sf.write(WAV_DIR / name, audio, sr)
        manifest.append({
            "file": f"wav/{name}",
            "fleurs_id": item["id"],
            "transcription": item["transcription"],
            "raw_transcription": item.get("raw_transcription"),
            "gender": item.get("gender"),
            "duration_sec": round(dur, 2),
            "sample_rate": sr,
        })
        kept += 1

    with open(BASE / "manifest.json", "w", encoding="utf-8") as f:
        json.dump({"source": SOURCE, "n_files": len(manifest), "files": manifest},
                  f, ensure_ascii=False, indent=2)

    durs = sorted(m["duration_sec"] for m in manifest)
    print(f"Сохранено фраз: {len(manifest)} в {WAV_DIR}")
    print(f"Длительности: мин {durs[0]:.1f} с / макс {durs[-1]:.1f} с, "
          f"суммарно {sum(durs):.0f} с")
    print(f"Длиннее 8 с: {sum(d > 8 for d in durs)} шт.")


if __name__ == "__main__":
    main()
