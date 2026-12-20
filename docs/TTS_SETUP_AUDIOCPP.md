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
