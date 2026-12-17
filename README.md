# Шумоподавление речи с VAD

Учебный проект по обработке речи. Проверяем, помогает ли подавление фонового шума уменьшить число ошибок автоматического распознавания.

Если человек начинает говорить сразу, первые 0,5 секунды записи содержат и фон, и часть фразы. Фильтр может принять речь за шум. Поэтому мы сравниваем два способа оценки шума — по началу записи и по паузам, которые находит детектор речи Silero VAD. В обоих случаях используем один фильтр спектрального вычитания.

[Обработка одного WAV](#обработка-одной-записи) · [Демо Streamlit](#демо-интерфейс) · [Эксперимент и WER](#эксперимент)

## Установка

Выполняйте команды из корня репозитория. Примеры рассчитаны на macOS и Linux.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Этого достаточно для CLI и демо. Для эксперимента можно сразу установить `requirements-experiment.txt` вместо `requirements.txt`.

## Обработка одной записи

В репозитории есть русские фразы [FLEURS](fleurs_ru_sample/README.md). Сравнить оба способа оценки шума можно на одной из них.

```bash
mkdir -p report
.venv/bin/python denoise.py fleurs_ru_sample/wav/1791.wav -o report/vad.wav
.venv/bin/python denoise.py fleurs_ru_sample/wav/1791.wav -o report/first.wav --noise-window first --strength 1.0
```

Для своей записи замените путь к `1791.wav`. Программа сводит каналы в моно, приводит частоту дискретизации к 16 кГц и сохраняет WAV той же длительности. Каталог для выходного файла должен существовать.

| Параметр | Что меняет |
|---|---|
| `--noise-window vad` | Оценивает шум по паузам. Используется по умолчанию |
| `--noise-window first` | Берёт первые 0,5 с. Подходит для записи с начальной паузой |
| `--strength` | Задаёт силу вычитания. По умолчанию `1.0`. Значение `0` отключает вычитание, отрицательные значения недопустимы |

[Как устроен спектральный фильтр и как его проверяли](docs/issue1_spectral_filter.md)

## Разметка речи и пауз

```bash
mkdir -p report
.venv/bin/python -m speech_denoise.cli vad fleurs_ru_sample/wav/1791.wav \
  --plot report/vad.png --json report/vad.json
```

Silero VAD находит речь. Для оценки шума подходят промежутки между фразами и тишина в начале и конце записи. Программа отступает по 0,15 с от обоих краёв каждого промежутка и оставляет участки длиной от 0,25 с. Если в сумме набралось меньше 0,4 с, обработка в режиме `vad` останавливается. Можно повторить запуск с `--noise-window first`.

На графике видны границы речи и выбранных пауз. В JSON они указаны в секундах и в отсчётах. Интервал `[start, end)` включает отсчёт `start` и заканчивается перед `end`.

## Демо-интерфейс

```bash
.venv/bin/streamlit run app.py
```

Загрузите свой WAV или выберите фразу FLEURS. В интерфейсе можно посмотреть разметку, скачать JSON, прослушать зашумлённые и обработанные версии, а также очистить саму загруженную запись. На боковой панели настраиваются параметры пауз и сила вычитания.

Белый и розовый шум доступны сразу. Демо добавит уличный шум, если найдёт `data/STRAFFIC/ch01.wav` или `data/street_commons.wav`. Эти файлы в репозиторий не входят.

## Эксперимент

Скрипты для [задачи №3](https://github.com/mrpeet21/speech-denoising-cli/issues/3) сравнивают четыре версии каждой фразы — чистую (`clean`), зашумлённую (`noisy`) и две обработанные (`first_0p5s` и `vad_pauses`). Оба метода получают копии одной и той же смеси. Настройки фильтра совпадают. Меняются только интервалы, по которым оценивается шум.

### 1. Создать смеси и запустить фильтр

`requirements-experiment.txt` включает основные зависимости, `faster-whisper`, `pesq` и `pystoi`. Для сборки `pesq` может понадобиться компилятор C.

```bash
.venv/bin/python -m pip install -r requirements-experiment.txt
.venv/bin/python -m scripts.issue3_experiment fleurs_ru_sample/wav report/issue3
```

Укажите каталог чистых WAV и новый или пустой каталог результатов. Имена записей без расширения должны быть уникальны во всех подкаталогах.

По умолчанию скрипт добавляет белый и розовый шум при отношении сигнал/шум (SNR) **0, 5 и 10 дБ**. Мощность рассчитывается по всей фразе. При 0 дБ мощности речи и шума равны. Чтобы выбрать другие уровни, передайте, например, `--snr 5 10`.

Для прогона с уличным шумом из [DEMAND](https://zenodo.org/records/1227121) извлеките первый канал STRAFFIC и укажите его через `--demand-wav`.

```bash
mkdir -p data
curl -fL https://zenodo.org/records/1227121/files/STRAFFIC_16k.zip -o data/STRAFFIC_16k.zip
unzip -n data/STRAFFIC_16k.zip STRAFFIC/ch01.wav -d data
.venv/bin/python -m scripts.issue3_experiment fleurs_ru_sample/wav report/issue3-street \
  --demand-wav data/STRAFFIC/ch01.wav
```

Для DEMAND нужен монофайл WAV 16 кГц не короче самой длинной фразы. Для каждой фразы скрипт выбирает один непрерывный фрагмент улицы и использует его на всех уровнях SNR. Смещение зависит от идентификатора фразы и длины записей, поэтому порядок файлов на него не влияет.

| Прогон на 19 WAV из репозитория | Смесей | Строк в `metrics.csv` |
|---|---:|---:|
| Белый и розовый шум | 114 | 228 |
| Белый, розовый и уличный шум | 171 | 342 |

У каждой смеси две строки в `metrics.csv`. Например, для `1791.wav` с белым шумом при 5 дБ одна строка описывает результат `first_0p5s`, вторая — `vad_pauses`. Если VAD не нашёл пригодных пауз, вторая строка получает статус `no_usable_vad_pause`, а первый результат сохраняется.

### 2. Подготовить эталонные тексты

Для FLEURS команда ниже создаёт `report/fleurs_refs.csv` из [манифеста](fleurs_ru_sample/manifest.json). В манифесте 20 записей для 19 WAV. У `1757.wav` две одинаковые расшифровки, поэтому команда убирает повтор.

```bash
mkdir -p report
.venv/bin/python - <<'PY'
import csv
import json
from pathlib import Path

manifest = json.loads(Path("fleurs_ru_sample/manifest.json").read_text(encoding="utf-8"))
refs = {(Path(item["file"]).stem, item["transcription"]) for item in manifest["files"]}
with Path("report/fleurs_refs.csv").open("w", encoding="utf-8-sig", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["sample_id", "reference_text"])
    writer.writerows(sorted(refs))
PY
```

Для своих записей заполните `reference_text` в файле `transcripts_template.csv` из каталога прогона и передайте его через `--references`. У каждого `sample_id` должна быть одна строка. Если текст ещё не проверен, оставьте поле пустым.

### 3. Распознать речь и сравнить результаты

```bash
.venv/bin/python -m scripts.score_issue3 report/issue3 \
  --references report/fleurs_refs.csv \
  --model small --language ru --device cpu --compute-type int8
```

Скрипт использует `faster-whisper`. Для прогона с DEMAND замените `report/issue3` на `report/issue3-street`. Без `--references` скрипт сохраняет только гипотезы распознавания. Настройки распознавания одинаковы для всех версий. При подсчёте ошибок регистр и пунктуация игнорируются, «ё» приравнивается к «е».

Все отчёты сохраняются в каталоге прогона. **Начните с `wer_summary.csv`.** Для одного вида шума и уровня SNR сравните `noisy`, `first_0p5s` и `vad_pauses`. Чем меньше WER, тем меньше ошибок на слово. Сводный WER равен сумме замен, удалений и вставок, делённой на общее число слов в эталонах.

В сводку входят фразы с WER всех четырёх версий. Для смеси и обоих результатов обработки также нужны PESQ (оценка качества речи) и STOI (оценка разборчивости). Их считают по сохранённым WAV относительно чистой записи. Если во всём прогоне нет ни одной акустической оценки, скрипт предупреждает об этом и сравнивает только WER.

| Файлы в каталоге прогона | Что проверить |
|---|---|
| `metrics.csv`, `vad_summary.csv` | Измеренный SNR, PESQ и STOI до и после фильтрации, число пропусков VAD |
| `asr_transcripts.csv`, `wer.csv` | Гипотезы для всех WAV и индивидуальные ошибки для фраз с эталоном |
| `paired_metrics.csv`, `wer_summary.csv` | Какие фразы вошли в сравнение и каковы результаты по каждому условию |
| `listening_candidates.csv` | Пути к WAV, где после обработки WER снизился, вырос или остался прежним |
| `divergence_examples.csv`, `divergence_summary.json` | Случаи, когда PESQ или STOI выросли, а WER ухудшился. Для первых десяти строятся спектрограммы |

[Подробное описание эксперимента и отчётов](docs/issue3_experiment.md#распознавание-и-сравнение)

## Структура проекта

| Файл | Назначение |
|---|---|
| `denoise.py`, `app.py` | Командная строка и демо Streamlit |
| `speech_denoise/io.py` | Общие функции WAV. `load_wav(..., strict=True)` проверяет формат DEMAND, `save_wav(..., read_back=True)` возвращает записанные отсчёты для PESQ и STOI |
| `speech_denoise/vad.py`, `speech_denoise/plot.py` | Разметка речи, выбор пауз и график |
| `speech_denoise/spectral.py`, `speech_denoise/cli.py` | Фильтр и команды обработки |
| `scripts/issue3_experiment.py` | Генерация шума, обработка и расчёт акустических метрик |
| `scripts/score_issue3.py` | Распознавание, расчёт WER, отбор примеров и спектрограммы |
| `scripts/issue3_common.py` | Имена вариантов и запись CSV |
| `fleurs_ru_sample/` | Русские фразы FLEURS с эталонными текстами (CC BY 4.0) |
| [Шаблон CSV](results/issue3/transcripts_template.csv) | Идентификаторы 19 записей и поля для ручной разметки |

## Задачи и статус

- [x] [№1](https://github.com/mrpeet21/speech-denoising-cli/issues/1) — Екатерина реализовала спектральное вычитание.
- [x] [№2](https://github.com/mrpeet21/speech-denoising-cli/issues/2) и [№4](https://github.com/mrpeet21/speech-denoising-cli/issues/4) — Настя реализовала VAD, CLI и демо Streamlit.
- [x] [Скрипты эксперимента](https://github.com/mrpeet21/speech-denoising-cli/pull/5) — Данил (`danyakyd`) добавил генерацию смесей, сравнение двух методов и расчёт WER, PESQ и STOI.
- [ ] [№3](https://github.com/mrpeet21/speech-denoising-cli/issues/3) — собрать по пять фраз от каждого участника, включая записи с начальной паузой и без неё. Подготовить итоговую таблицу WER и примеры для прослушивания.
