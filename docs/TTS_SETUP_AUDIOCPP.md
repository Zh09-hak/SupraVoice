# Установка и запуск моделей озвучки через audio.cpp (Windows, AMD, Vulkan)

Составлено 19.12.2026 по README и docs репозитория https://github.com/0xShug0/audio.cpp. Команды я в песочнице
не запускал (там нет Windows и видеокарты), поэтому названия файлов и флагов сверяй с `--help` и страницей релизов.

## Что это и зачем
audio.cpp это один движок на C++ (ggml) для десятков аудиомоделей без Python. Работает на CPU, Vulkan, CUDA и HIP,
есть готовые сборки под Windows x64. В нём есть и Higgs Audio v3, и Qwen3-TTS, и другие модели с клонированием
голоса и русским языком. Значит, все кандидаты запускаются одинаково и сравниваются на одном стенде.
В WebUI есть вкладка Arena: одни и те же входные данные на нескольких моделях рядом, с метриками.

## 1. Скачать
Страница релизов: https://github.com/0xShug0/audio.cpp/releases/latest
Нужен архив с `windows-x64-vulkan` в имени (обычный, не `cpu`). Распаковать, например, в `C:\audiocpp`.
Для карты AMD Vulkan проще всего: он ставится вместе с драйвером видеокарты. Сборки HIP/ROCm для AMD делает сообщество,
для твоей RX 6900 XT они не проверены.

## 2. Проверить, что видна видеокарта
```powershell
cd C:\audiocpp
.\audiocpp_cli.exe --list-devices
```
В списке должна быть RX 6900 XT (Vulkan). Если нет, обнови драйвер AMD.

## 3. Запустить сервер с интерфейсом
```powershell
.\audiocpp_server.exe --ui --ui-management --backend vulkan
```
Открыть http://127.0.0.1:8080. Ключ `--ui-management` включает каталог моделей и скачивание из интерфейса.
Перед этим выгрузи модель перевода из LM Studio: озвучке нужна видеопамять.

## 4. Скачать модели в интерфейсе (Q8, формат GGUF)
| Модель (family) | Русский | Лицензия, коммерческое использование* |
|---|---|---|
| Qwen3-TTS 1.7B Base (`qwen3_tts`) | да | Apache-2.0, да |
| VoxCPM2 (`voxcpm2`) | да | Apache-2.0, да |
| CosyVoice3 (`cosyvoice3`) | да | Apache-2.0, да |
| Confucius4-TTS (`confucius4_tts`) | да | Apache-2.0, да |
| Higgs Audio v3 TTS 4B (`higgs_audio_tts`) | да | Boson Research and Non-Commercial, нет |
*по таблице docs/model_licenses.md проекта audio.cpp, проверена 21.09.2026; это сводка, не юридический совет.
Higgs качай как «эталон качества», а не как кандидата для продукта. Chatterbox в audio.cpp без русского, OmniVoice
после смены лицензии некоммерческий.
Если скачивание из интерфейса не работает, GGUF лежат в https://huggingface.co/audio-cpp/audio.cpp-gguf.

## 5. Быстрое прослушивание
В интерфейсе открой клонирование голоса: загрузи `results\tts_eval\refs\Lincoln.wav`, впиши английский текст образца
(`ref_text_en` из `refs.csv`), язык русский, текст из `lines.csv`. Послушай каждую модель. Так за 15 минут видно, какие
модели вообще звучат прилично и стоит ли их гнать через весь тест.

## 6. Полный прогон 19 реплик для автоматической оценки
Пример для Higgs (пути поправь под свои):
```powershell
python scripts\supravoice_tts_generate_audiocpp.py --cli C:\audiocpp\audiocpp_cli.exe --family higgs_audio_tts --model C:\audiocpp\models\Higgs-Audio-v3-TTS-4B-GGUF\higgs-audio-v3-tts-4b-q8_0.gguf --name higgs_v3_q8
```
Для других моделей меняются `--family`, `--model`, `--name`. Если модели нужен параметр языка, добавь в конец
`--extra --language ru` (точное имя флага смотри в `.\audiocpp_cli.exe --help`). Сначала проверь на трёх репликах
(`--limit 3`). Результат: `results\tts_eval\<name>\scene3_L001.wav` и так далее.

## 7. Оценка и слепое прослушивание
```powershell
python scripts\supravoice_tts_benchmark.py --asr-dir models\sherpa-onnx-nemo-transducer-giga-am-v3-russian-2025-12-16 --embedding models\sherpa\3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx
```
Дальше слушай файлы в `results\tts_eval\blind`, ставь оценки в `listening_sheet.csv`, пуш в репозиторий.


## Первый прогон 20.12.2026: что вышло и что исправлено
Первый прогон без параметра языка дал английский акцент и мусор на коротких репликах. У `audiocpp_cli` есть `--language`,
генератор теперь передаёт `--language ru` сам. Перезапусти все модели под новыми именами (старые файлы пропускаются),
например `--name higgs_v3_q8_ru`.

Дополнительные варианты для двух лучших моделей:
- `--no-reference-text`: образец голоса без английского текста, акцент от английского образца может уменьшиться.
- Если акцент остаётся, план Б: сначала озвучить русский текст нативным русским голосом без клонирования, затем перенести
  тембр персонажа моделью конверсии голоса (в audio.cpp есть seed_vc и vevo2). Не проверено.

Если модель пишет `failed`, ошибка теперь сохраняется в `results\tts_eval\<имя>\_errors.log` (команда и полный текст).
Для Confucius4-TTS запусти с `--limit 1` и пришли этот файл.

В слепом листе новый столбец `russian_accent_1to5` (5 = звучит как носитель русского языка).


## Прогон без текста образца (одна команда)
```powershell
python scripts\supravoice_tts_matrix.py --cli C:\audiocpp\audiocpp_cli.exe --models-root C:\audiocpp\models
```
Прогоняет пять вариантов: `voxcpm2_noref`, `qwen3_noref`, `higgs_noref`, `cosyvoice3_cross`, `confucius4_noref` (файлы моделей ищет
по именам из твоих прошлых команд, отсутствующие пропускает). Быстрая проверка: добавь `--limit 2`. Потом `supravoice_tts_benchmark.py`
(слепой лист теперь из 8 реплик на модель) и оценки на слух, включая столбец про акцент.


## Раунд 3: что исправлено и что запускать дальше
Ошибки прошлого раунда: Qwen3 без текста образца нужно запускать как `--task tts`; CosyVoice3 не принимает `--language`;
Confucius4 не принимает текст образца; Drama3 английская модель. Матрица `supravoice_tts_matrix.py` обновлена
(варианты `qwen3_voiceonly`, `cosyvoice3_cross`, `voxcpm2_guid3`, `voxcpm2_steps20`, `voxcpm2_ultimate`).

### А. Самое перспективное: русская речь VoxCPM2 + замена голоса (Chatterbox VC)
1. В интерфейсе audio.cpp скачай модель Chatterbox (ключ `--ui-management`), она нужна только для конверсии.
2. Возьми готовую русскую речь `results\tts_eval\voxcpm2_noref` (19 файлов) и запусти:
```powershell
python scripts\supravoice_tts_vc_audiocpp.py --cli C:\audiocpp\audiocpp_cli.exe --model C:\audiocpp\models\chatterbox --source voxcpm2_noref --name voxcpm2_to_chatterbox_vc --limit 2
```
Путь к модели поправь под свой (папка с моделью Chatterbox). Если на двух репликах всё хорошо, убери `--limit 2`.

### Б. Confucius4 с ударениями
```powershell
pip install stressonnx razdel
python scripts\supravoice_add_stress.py
python scripts\supravoice_tts_generate_audiocpp.py --cli C:\audiocpp\audiocpp_cli.exe --family confucius4_tts --model C:\audiocpp\models\Confucius4-TTS-GGUF\confucius4-tts-orig.gguf --name confucius4_stress_acute --no-reference-text --lines results\tts_eval\lines_stress_acute.csv
python scripts\supravoice_tts_generate_audiocpp.py --cli C:\audiocpp\audiocpp_cli.exe --family confucius4_tts --model C:\audiocpp\models\Confucius4-TTS-GGUF\confucius4-tts-orig.gguf --name confucius4_stress_plus --no-reference-text --lines results\tts_eval\lines_stress_plus.csv
```
Скрипт создаёт две копии текста: со знаком ударения после гласной и с плюсом перед гласной. Какой формат модель поймёт, заранее
неизвестно, поэтому слушаем оба. Если знак читается как отдельный звук или портит слово, этот формат не подходит.

### В. Остальные варианты матрицы
```powershell
python scripts\supravoice_tts_matrix.py --cli C:\audiocpp\audiocpp_cli.exe --models-root C:\audiocpp\models
```


## Раунд 4
Не использовать: ударения в формате «плюс» (читается вслух), Qwen3 (в этой сборке нужен текст образца), Chatterbox VC (добавляет акцент).

### 1. Confucius4 со знаком ударения (U+0301)
Файл `results\tts_eval\lines_stress_acute.csv` уже есть. Запуск:
```powershell
python scripts\supravoice_tts_generate_audiocpp.py --cli C:\audiocpp\audiocpp_cli.exe --family confucius4_tts --model C:\audiocpp\models\Confucius4-TTS-GGUF\confucius4-tts-orig.gguf --name confucius4_stress_acute --no-reference-text --lines results\tts_eval\lines_stress_acute.csv
```
Потом `supravoice_tts_benchmark.py --only confucius4_noref confucius4_stress_acute`. Признак провала: ошибка распознавания и длина резко
выросли, как у варианта с плюсом.

### 2. Подбор описания голоса VoxCPM2 под каждого персонажа
Быстрая проверка (3 описания, 1 реплика):
```powershell
python scripts\supravoice_voice_design_search.py --cli C:\audiocpp\audiocpp_cli.exe --model C:\audiocpp\models\VoxCPM2-GGUF\voxcpm2-q8_0.gguf --asr-dir models\sherpa-onnx-nemo-transducer-giga-am-v3-russian-2025-12-16 --embedding models\sherpa\3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx --limit-descriptions 3 --lines-per-voice 1 --skip-final
```
Если работает, убери `--limit-descriptions` и `--skip-final`: на 6 персонажей около 100 генераций, финальные 19 реплик
попадут в `results\tts_eval\voxcpm2_design_best`.

### 3. Варианты VoxCPM2
```powershell
python scripts\supravoice_tts_matrix.py --cli C:\audiocpp\audiocpp_cli.exe --models-root C:\audiocpp\models
```


## Раунд 5: чистые образцы голоса
Образцы в `results\tts_eval\refs_clean` очищены от шума (особенно Donovan). Прогон с ними (те же модели, новые имена):
```powershell
python scripts\supravoice_tts_generate_audiocpp.py --cli C:\audiocpp\audiocpp_cli.exe --family voxcpm2 --model C:\audiocpp\models\VoxCPM2-GGUF\voxcpm2-q8_0.gguf --name voxcpm2_clean --no-reference-text --refs-dir refs_clean
python scripts\supravoice_tts_generate_audiocpp.py --cli C:\audiocpp\audiocpp_cli.exe --family confucius4_tts --model C:\audiocpp\models\Confucius4-TTS-GGUF\confucius4-tts-orig.gguf --name confucius4_clean --no-reference-text --refs-dir refs_clean
python scripts\supravoice_tts_generate_audiocpp.py --cli C:\audiocpp\audiocpp_cli.exe --family higgs_audio_tts --model C:\audiocpp\models\Higgs-Audio-v3-TTS-4B-GGUF\higgs-audio-v3-tts-4b-q8_0.gguf --name higgs_clean --no-reference-text --refs-dir refs_clean
```
Если захочешь очистить другие образцы: `supravoice_clean_refs.py --model models\sherpa\gtcrn_simple.onnx` (модель 0.5 МБ, ссылка в начале скрипта).


## Ударения: проверка расстановщика по твоему эталону
В окружении `stress_env` (нужны `torch` и `silero-stress`, CPU достаточно):
```powershell
conda activate stress_env
pip install torch silero-stress
python scripts\supravoice_compare_stress.py --gold results\tts_eval\lines_stress_acute.csv
```
Покажет долю совпавших слов и список расхождений, создаст `lines_stress_silero.csv`. Для озвучки с ним:
`--lines results\tts_eval\lines_stress_silero.csv`.


## Выбранный вариант: Confucius4 + лучшие ударения
```powershell
conda activate stress_env
pip install "stressonnx==0.0.3a32" silero-stress torch
python scripts\supravoice_stress.py --gold results\tts_eval\lines_stress_acute.csv --llm-url http://127.0.0.1:1234 --llm-model gemma-4-26b-a4b-it
python scripts\supravoice_tts_generate_audiocpp.py --cli C:\audiocpp\audiocpp_cli.exe --family confucius4_tts --model C:\audiocpp\models\Confucius4-TTS-GGUF\confucius4-tts-orig.gguf --name confucius4_best --no-reference-text --refs-dir refs_clean --lines results\tts_eval\lines_stress_best.csv
```
`--llm-url` необязателен (без него спорные слова решает первый движок). Имена, которые читаются неверно, добавляй в
`results\tts_eval\stress_dictionary.json` (знак ударения после гласной, `*` в конце покрывает окончания).
