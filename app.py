#!/usr/bin/env python3
"""Демо-интерфейс поверх пакета speech_denoise (Streamlit).

Запуск:
    .venv/bin/streamlit run app.py

Один поток: загрузка записи → исходная запись и разметка VAD (речь/паузы)
→ все зашумлённые варианты (виды шума × уровни SNR) → обработанные версии
двумя способами оценки шума (первые 0,5 с / паузы VAD). Микширование —
функции scripts/issue3_experiment.py, единые с батч-прогоном.
"""

import os
import hashlib
import io
import tempfile
import zipfile
from urllib.request import urlopen
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st

from scripts.issue3_experiment import colored_noise, mix_at_snr, seed_for, quality_scores, snr_db
from scripts.score_issue3 import word_errors, normalize
from speech_denoise.cli import first_window
from speech_denoise.io import TARGET_SR, load_wav
from speech_denoise.plot import plot_segments
from speech_denoise.spectral import NoUsableWindowsError, spectral_subtraction
from speech_denoise.vad import NoPausesError, noise_pauses, speech_segments

FLEURS_DIR = Path(__file__).parent / "fleurs_ru_sample"
STRAFFIC_WAV = Path(__file__).parent / "data" / "STRAFFIC" / "ch01.wav"
COMMONS_WAV = Path(__file__).parent / "data" / "street_commons.wav"

# Виды шума. Улица приходит из DEMAND (канал STRAFFIC, как --demand-wav
# в эксперименте) или из записи Wikimedia Commons (public domain) —
# запасной вариант, пока DEMAND не скачан.
STREET_FILES = {"straffic": STRAFFIC_WAV, "street_commons": COMMONS_WAV}
NOISE_LABELS = {
    "straffic": "улица (DEMAND STRAFFIC)",
    "street_commons": "улица (запись Commons, PD)",
    "white": "белый",
    "pink": "розовый",
}
NOISE_SHORT = {
    "straffic": "улица DEMAND",
    "street_commons": "улица",
    "white": "белый",
    "pink": "розовый",
}
# Уровни SNR — как в эксперименте issue #3 (по умолчанию у Данила).
SNR_LEVELS = (0, 5, 10)

st.set_page_config(page_title="Шумоподавление речи", layout="wide")
st.title("Шумоподавление речи с VAD")
st.caption("Конвейер: WAV → Silero VAD → паузы для оценки шума → спектральное вычитание")


def to_wav_bytes(audio: np.ndarray, sr: int = TARGET_SR) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV")
    return buf.getvalue()


@st.cache_data(show_spinner="Ищу границы речи…")
def run_vad(audio: np.ndarray, margin: float, min_pause: float, min_total: float):
    """Разметка речи и пауз. Кэш — модель не перезапускается на каждый слайдер."""
    speech = speech_segments(audio)
    try:
        pauses = noise_pauses(audio, speech=speech, margin=margin,
                              min_pause=min_pause, min_total=min_total)
        message = None
    except NoPausesError as e:
        pauses, message = [], str(e)
    return speech, pauses, message


def segments_table(segments, kind: str) -> pd.DataFrame:
    return pd.DataFrame({
        "тип": kind,
        "start, отсч.": [s.start for s in segments],
        "end, отсч.": [s.end for s in segments],
        "start, с": [round(s.sec()[0], 2) for s in segments],
        "end, с": [round(s.sec()[1], 2) for s in segments],
        "длина, с": [round(s.dur, 2) for s in segments],
    })


def load_fleurs_manifest() -> list[dict]:
    try:
        with open(FLEURS_DIR / "manifest.json", encoding="utf-8") as f:
            files = json.load(f)["files"]
    except (OSError, KeyError, json.JSONDecodeError):
        return []
    # на свежем клоне wav-файлов может не быть — показываем только доступные
    return [f for f in files if (FLEURS_DIR / f["file"]).exists()]


@st.cache_data(show_spinner="Загружаю шум улицы…")
def load_street(path: str) -> np.ndarray:
    return load_wav(path, strict=True)[0]


@st.cache_data(show_spinner="Готовлю зашумлённый вариант и обрабатываю…")
def build_case(
    clean: np.ndarray,
    sample_id: str,
    kind: str,
    snr: int,
    strength: float,
    enhanced: bool,
    margin: float,
    min_pause: float,
    min_total: float,
):
    """Микширует чистую запись с шумом и обрабатывает двумя методами.

    Как в run_experiment: шум масштабируется до заданного SNR, пик смеси
    ограничивается; фрагмент улицы выбирается сидом по sample_id (один на
    все уровни), синтетика — сидом по (sample_id, вид, SNR). Возвращает
    (масштабированная чистая, зашумлённая, фильтр по 0,5 с, фильтр по
    паузам VAD | None, сообщение об отказе, число пауз).
    """
    if kind in STREET_FILES:
        traffic = load_street(str(STREET_FILES[kind]))
        if len(traffic) < len(clean):
            raise ValueError(
                f"Запись улицы ({len(traffic) / TARGET_SR:.0f} с) короче "
                f"фразы {sample_id} ({len(clean) / TARGET_SR:.0f} с)"
            )
        start = seed_for(sample_id, kind) % (len(traffic) - len(clean) + 1)
        noise = traffic[start:start + len(clean)]
    else:
        rng = np.random.default_rng(seed_for(sample_id, kind, snr))
        noise = colored_noise(len(clean), kind, rng)

    scaled_clean, scaled_noise = mix_at_snr(clean, noise, snr)
    noisy = scaled_clean + scaled_noise

    first = spectral_subtraction(noisy.copy(), TARGET_SR, first_window(noisy, TARGET_SR),
                                 strength=strength, suppress_residual=enhanced)
    vad, note, n_pauses = None, "", 0
    try:
        pauses = noise_pauses(noisy.copy(), TARGET_SR, margin=margin,
                              min_pause=min_pause, min_total=min_total)
        n_pauses = len(pauses)
        vad = spectral_subtraction(noisy.copy(), TARGET_SR, pauses, strength=strength, suppress_residual=enhanced)
    except (NoPausesError, NoUsableWindowsError) as e:
        note = str(e)
    return scaled_clean, noisy, first, vad, note, n_pauses


with st.sidebar:
    st.header("Параметры выбора пауз")
    margin = st.slider("Отступ от границ речи (margin), с", 0.0, 0.4, 0.15, 0.05,
                       help="Чтобы в оценку шума не попадали «хвосты» слов")
    min_pause = st.slider("Минимальная длина паузы, с", 0.1, 1.0, 0.25, 0.05)
    min_total = st.slider("Минимальная сумма пауз, с", 0.2, 1.0, 0.4, 0.1,
                          help="Меньше — VAD откажется оценивать шум")
    st.divider()
    st.header("Фильтр")
    strength = st.slider("Сила вычитания (strength)", 0.0, 3.0, 1.0, 0.25,
                         help="Больше 1 — шум убирается сильнее, но могут появиться "
                              "«музыкальные» искажения; меньше 1 — мягче и тише")
    enhanced = st.toggle("Подавлять остаточный шум", value=False,
                         help="Дополнительная маска ослабляет частоты с низким отношением сигнала к шуму. Может приглушать тихие согласные.")
    st.divider()
    st.caption("Изменение параметров пересчитывает разметку, зашумление и фильтры.\n\n"
               "Формат проекта: моно WAV 16 кГц. Всё остальное приводится автоматически.")

# ---------------------------------------------------------------------------
# Загрузка: единственное место. Без файла — демо-фраза FLEURS с транскриптом.
# ---------------------------------------------------------------------------
uploaded = st.file_uploader("Загрузите запись (wav/flac/ogg)", type=["wav", "flac", "ogg"])
audio = sample_id = transcript = None
if uploaded is not None:
    try:
        audio, sr = load_wav(uploaded)
        sample_id, transcript = Path(uploaded.name).stem, None
    except Exception as e:
        st.error(f"Не удалось прочитать файл: {e}. Формат первой версии — моно WAV 16 кГц.")
else:
    fleurs_files = load_fleurs_manifest()
    if fleurs_files:
        st.info("Файл не загружен — покажу демо-фразу FLEURS (с транскриптом). "
                "Загрузите свою запись, чтобы заменить.")
        labels = [f"{f['fleurs_id']}: {f['transcription'][:38]}…" for f in fleurs_files]
        idx = st.selectbox("Демо-фраза (FLEURS ru_ru)", range(len(labels)),
                           format_func=lambda i: labels[i])
        entry = fleurs_files[idx]
        audio, sr = load_wav(FLEURS_DIR / entry["file"])
        sample_id, transcript = str(entry["fleurs_id"]), entry["transcription"]
    else:
        st.info("Загрузите запись (или положите срез FLEURS в fleurs_ru_sample/ для демо).")

if audio is None:
    st.stop()

# ---------------------------------------------------------------------------
# 1. Исходная запись и разметка VAD
# ---------------------------------------------------------------------------
st.header("1 · Исходная запись")
st.audio(to_wav_bytes(audio))
if transcript:
    st.caption(f"Текст: «{transcript}»")
speech, pauses, message = run_vad(audio, margin, min_pause, min_total)

speech_sec = sum(s.dur for s in speech)
pauses_sec = sum(p.dur for p in pauses)
c1, c2, c3 = st.columns(3)
c1.metric("Длительность", f"{len(audio) / TARGET_SR:.1f} с")
c2.metric("Речь", f"{speech_sec:.1f} с ({len(speech)} участк.)")
c3.metric("Паузы для оценки шума", f"{pauses_sec:.2f} с ({len(pauses)} шт.)")

if message:
    st.warning(f"{message}. Попробуйте уменьшить отступ или минимальную длину "
               "паузы в боковой панели.")

st.pyplot(plot_segments(audio, TARGET_SR, speech, pauses))

tab1, tab2 = st.tabs(["Речь", "Паузы (оценка шума)"])
with tab1:
    st.dataframe(segments_table(speech, "речь"), width="stretch", hide_index=True)
with tab2:
    if pauses:
        st.dataframe(segments_table(pauses, "пауза"), width="stretch", hide_index=True)
    else:
        st.write("—")

markup = {
    "sr": TARGET_SR,
    "duration_sec": round(len(audio) / TARGET_SR, 3),
    "speech": [s.as_tuple() for s in speech],
    "noise_pauses": [p.as_tuple() for p in pauses],
    "speech_sec": [[round(v, 3) for v in s.sec()] for s in speech],
    "noise_pauses_sec": [[round(v, 3) for v in p.sec()] for p in pauses],
}
st.download_button("Скачать разметку (JSON)",
                   data=json.dumps(markup, ensure_ascii=False, indent=2),
                   file_name="vad_markup.json", mime="application/json")

# ---------------------------------------------------------------------------
# 2. Все зашумлённые варианты: виды шума × уровни SNR
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Загружаю уличный шум DEMAND с Zenodo…")
def ensure_straffic():
    if STRAFFIC_WAV.is_file():
        return STRAFFIC_WAV
    url = "https://zenodo.org/records/1227121/files/STRAFFIC_16k.zip"
    checksum = hashlib.md5(usedforsecurity=False)
    with tempfile.TemporaryFile() as archive:
        with urlopen(url, timeout=45) as response:
            while chunk := response.read(1024 * 1024):
                checksum.update(chunk)
                archive.write(chunk)
        if checksum.hexdigest() != "2efa87262f272bbf9ba578088e81939c":
            raise ValueError("Контрольная сумма архива DEMAND не совпала")
        with zipfile.ZipFile(archive) as source:
            wav = source.read("STRAFFIC/ch01.wav")
    STRAFFIC_WAV.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=STRAFFIC_WAV.parent) as tmp:
        path = Path(tmp) / "ch01.wav"
        path.write_bytes(wav)
        path.replace(STRAFFIC_WAV)
    return STRAFFIC_WAV


if not STRAFFIC_WAV.exists() and not COMMONS_WAV.exists():
    try:
        ensure_straffic()
    except (OSError, ValueError, zipfile.BadZipFile, KeyError) as exc:
        st.warning(f"Не удалось загрузить уличный шум DEMAND ({exc}). "
                   "Доступны белый и розовый шум.")

kinds = [k for k in (*STREET_FILES, "white", "pink")
         if k not in STREET_FILES or STREET_FILES[k].exists()]

st.divider()
st.header("2 · До и после фильтрации")
if "straffic" in kinds:
    st.caption("Улица — [DEMAND, STRAFFIC, канал 1](https://zenodo.org/records/1227121) "
               "· J. Thiemann, N. Ito, E. Vincent · CC BY. Фрагменты смешаны с речью.")
st.caption("Исходная запись с добавленным шумом разных видов и уровней "
           f"громкости (SNR {', '.join(f'{s} дБ' for s in SNR_LEVELS)}). "
           "Чем меньше SNR, тем сильнее шум заглушает речь.")

cases = {}
for kind in kinds:
    st.subheader(NOISE_LABELS[kind])
    for snr in SNR_LEVELS:
        try:
            case = build_case(audio, sample_id, kind, snr, strength, enhanced,
                              margin, min_pause, min_total)
        except ValueError as exc:
            st.warning(f"{snr} дБ · {exc}")
            continue
        cases[kind, snr] = case
        cols = st.columns(3)
        for col, label, track in zip(cols, ("До", "Первые 0,5 с", "Паузы VAD"), case[1:4]):
            col.caption(f"{snr} дБ · {label}")
            if track is None:
                col.caption(case[4])
            else:
                col.audio(to_wav_bytes(track))

if not cases:
    st.stop()


@st.cache_data(show_spinner=False, max_entries=512)
def measure(ref_bytes, wav_bytes):
    ref = sf.read(io.BytesIO(ref_bytes), dtype="float32")[0]
    wav = sf.read(io.BytesIO(wav_bytes), dtype="float32")[0]
    p, s = quality_scores(ref, wav, TARGET_SR)
    return p if p != "" else None, s if s != "" else None, round(snr_db(ref, wav), 2)


@st.cache_resource(show_spinner="Загружаю модель распознавания Whisper tiny…")
def recognizer():
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from faster_whisper import WhisperModel
    return WhisperModel("tiny", device="cpu", compute_type="int8", cpu_threads=2)


@st.cache_data(show_spinner=False, max_entries=512)
def recognize(wav_bytes):
    samples = sf.read(io.BytesIO(wav_bytes), dtype="float32")[0]
    segments, _ = recognizer().transcribe(samples, language="ru", beam_size=5,
                                          vad_filter=False)
    return " ".join(seg.text.strip() for seg in segments).strip()


st.divider()
st.header("3 · Сравнение WER, STOI и PESQ")
st.caption("Текущая запись · " + ("с дополнительным подавлением" if enhanced else "спектральное вычитание")
           + f" · сила {strength:g}. Для каждого условия сравниваются те же WAV, что в плеерах.")
st.write("**WER ↓** — ошибки распознавания в процентах. **STOI ↑** — разборчивость. "
         "**PESQ ↑** — качество звучания. **SNR ↑** учитывает и остаточный шум, и искажения речи.")
if uploaded is not None:
    transcript = st.text_input("Эталонный текст на русском для WER", placeholder="Введите дословную расшифровку")
    st.caption("Эталон для PESQ и STOI — загруженная запись до добавления шума. Уже имеющийся фон входит в эталон.")
has_ref = bool(normalize(transcript or ""))
st.caption("Распознавание выполняется на сервере приложения через Whisper tiny (ru, int8). "
           "В пакетном эксперименте используется small. Результаты разных моделей могут отличаться.")
options = list(cases)
selected = st.selectbox("Условие для WER", options,
                        format_func=lambda k: f"{NOISE_SHORT[k[0]]} · {k[1]} дБ")
one, all_col = st.columns(2)
run_one = one.button("Рассчитать WER для трёх версий", disabled=not has_ref)
run_all = all_col.button("Рассчитать WER для всех условий", disabled=not has_ref)
if not has_ref:
    st.info("Для WER нужна расшифровка. Остальные метрики доступны без неё.")

rows, jobs = [], []
with st.spinner("Сравниваю записи с оригиналом…"):
    for key, (ref, noisy, first, vad, note, _) in cases.items():
        kind, snr = key
        reference = to_wav_bytes(ref)
        for label, track in (("До", noisy), ("Первые 0,5 с", first), ("Паузы VAD", vad)):
            row = {"Шум": NOISE_SHORT[kind], "Вход, дБ": snr, "Вариант": label,
                   "WER, % ↓": None, "STOI ↑": None, "PESQ ↑": None, "SNR, дБ ↑": None}
            rows.append(row)
            if track is None:
                row["Вариант"] += " (нет пауз)"
                continue
            wav = to_wav_bytes(track)
            row["PESQ ↑"], row["STOI ↑"], row["SNR, дБ ↑"] = measure(reference, wav)
            jobs.append((key, row, wav, hashlib.sha256(wav).hexdigest()))

table = st.empty()
st.caption("Прочерк означает, что оценка не рассчитана. Для WER выберите условие или запустите все строки.")
hypotheses = st.session_state.setdefault("asr_texts", {})
def render_scores():
    for _, row, _, digest in jobs:
        if has_ref and digest in hypotheses:
            errors, words = word_errors(transcript, hypotheses[digest])
            row["WER, % ↓"] = round(100 * errors / words, 2)
    table.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=38 + 35 * len(rows),
                    column_config={c: st.column_config.NumberColumn(format=fmt) for c, fmt in
                                   [("WER, % ↓", "%.2f"), ("PESQ ↑", "%.3f"), ("STOI ↑", "%.4f"), ("SNR, дБ ↑", "%.2f")]})

render_scores()
auto = uploaded is None and "auto_wer_started" not in st.session_state
if has_ref and (run_all or run_one or auto):
    st.session_state.auto_wer_started = True
    pending = [job for job in jobs if (run_all or job[0] == selected) and job[3] not in hypotheses]
    if pending:
        progress = st.progress(0, text="Распознаю речь…")
        try:
            recognizer()
            for i, (_, row, wav, digest) in enumerate(pending, 1):
                hypotheses[digest] = recognize(wav)
                progress.progress(i / len(pending), text=f"WER · {i} из {len(pending)}")
                render_scores()
        except Exception as exc:
            st.warning(f"Распознавание не завершено ({type(exc).__name__}). Повторите расчёт WER.")
            import logging
            logging.exception("WER failed")
        finally:
            progress.empty()

st.download_button("Скачать таблицу CSV", pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig"),
                   file_name="speech_metrics.csv", mime="text/csv")
if has_ref:
    with st.expander("Текст распознавания и эталон"):
        st.write("Эталон", transcript)
        for key, row, _, digest in jobs:
            if digest in hypotheses:
                st.write(f"{row['Шум']} · {key[1]} дБ · {row['Вариант']}", hypotheses[digest] or "Речь не распознана")
