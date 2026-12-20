# SupraVoice — передача контекста для ассистента (ветка `assistant/dev`)

Создано 21.12.2026. Файл нужен, чтобы новый чат с ассистентом мог продолжить работу без пересказа.
Обновляется в конце каждого этапа. Живёт только в ветке `assistant/dev`.

## Правила работы (заданы владельцем)
1. Ассистент работает только в ветке `assistant/dev`. Из других веток можно читать и копировать нужные файлы, но не писать в них.
2. `main`, `gpt/supravoice-next-phase`, `claude/*` не трогать. Слияние в `main` — решение владельца.
3. Владелец чередует ChatGPT, Claude и ассистента по лимитам. Файлы между ветками переносит владелец вручную.
4. Игровое аудио не удалять; репозиторий владелец позже сделает приватным сам.
5. Честность замеров: число честно только на данных, не виденных при выборе настройки; оговорки рядом с числом; не писать в отчёт больше, чем показал замер. Контракт: `SUPRAVOICE_BENCHMARK_PROTOCOL.md`.

## Цель проекта
Универсальная локальная программа нейро дубляжа любых игр на русский без опоры на субтитры (они литературные).
Нужны: своё распознавание речи, диаризация и реестр персонажей, свой перевод, клонирование голосов, подгонка по
времени, сведение. ПК владельца: Windows 11, Ryzen 5 7500F, RX 6900 XT 16 ГБ (AMD, Vulkan, без CUDA), 32 ГБ DDR5,
бесплатные модели. Тестовая игра: Mafia III, три размеченные владельцем сцены.

## Карта веток (на 21.12.2026)
| Ветка | Tip | Что там |
|---|---|---|
| `main` | `b8aa6d1` | старая база: скрипты, эталоны, история; отстаёт от рабочих веток |
| `gpt/supravoice-next-phase` | `d6e4490` | самая полная: пакет `supravoice/` (адаптеры, Registry v2, профили проектов), WhisperX alignment, word-timing benchmark, обе истории (`history_of_creating.txt` 2.7 МБ, `claude_history.txt` 85 КБ), `history_updates/`, `NEXT_PHASE_PLAN.md` |
| `claude/word-turn-diarization` | `7d3d19e` | эксперименты Claude: диаризация, перевод, TTS через audio.cpp, `results/embedding_benchmark/REPORT.md`, `docs/CLAUDE_HANDOFF.md`, wav-ы `results/tts_eval/` |
| `assistant/dev` | от `d6e4490` | эта ветка: handoff + исправленный TTS matrix |
| `claude-dev`, `claude-work`, `verified-enrollment-validation`, `experiment/verified-enrollment-validation-2026-12-13` | — | старые промежуточные ветки, не использовать как источник свежего состояния |

Ветки не слиты. Последние коммиты обеих рабочих веток — 20.12.2026 (вечер): Claude-линия остановлена на оценках
владельца новых TTS-моделей, GPT-линия — на подготовке word-timing benchmark.

## Что уже измерено (кратко; подробности в источниках)
- **ASR**: Parakeet TDT 0.6B v2 INT8 (sherpa-onnx). Таймкоды слов `approximate_token_end` — приблизительные.
- **Диаризация** (Claude, `results/embedding_benchmark/REPORT.md`): реплики режутся по словам Parakeet (конец
  предложения или пауза 0.3 с), группировка голосом ERes2Net, порог 0.75, короткие (<0.8 с) к ближайшей группе.
  B3 F1: сцена 1 0.81–0.83, сцена 3 0.96–0.97. Пороги подбирались на трёх сценах — нужна четвёртая как экзамен.
- **Реестр между сценами** (GPT, `results/eres2net_cross_scene_validation/report.md`, выполнено): 98/98 якорей
  (сцены 1/2/3 = 35/7/56), top-1 48/48 для знакомых (Donovan 12, Lincoln 35, Blake 1), 15 незнакомцев
  (Cassandra, Vito, Burke). При 0.40: 100% знакомых, 14/15 незнакомцев отвергнуты; при 0.50: 44/48 и 15/15.
  Диапазоны перекрываются (min знакомых 0.443 < max незнакомцев 0.460) → порог НЕ калиброван, Registry v2
  `threshold=null`, только ранжирование. Sweep исследовательский, в project.json не копировать.
- **WhisperX forced alignment** (GPT, `docs/WHISPERX_FORCED_ALIGNMENT.md`): WAV2VEC2_ASR_BASE_960H, CPU, сцена 3,
  88 реплик, 716 слов после 35 ручных правок транскрипта + исправленный повторный прогон. Пересечения проверены
  владельцем на слух: L002/L003, L018/L019, L035/L036 — настоящие; L009/L010 и L019/L020 — нет. L010 «What»:
  владелец ≈36.70 с, модель 36.611–36.732 (score 0.264 — слабое место). Forced alignment ≠ точная истина.
- **Перевод** (Claude, REPORT.md §§9–12): единица перевода — предложение. Лучшая gemma-4-26b-a4b-it, запасная
  gemma-4-12b; qwen3.5-9b и qwen3-vl-8b не годятся, gpt-oss-20b буквальна. Эталон сцены 3:
  `results/translation/scene3_gold_ru.csv`. Русская речь Piper ≈19.5 символа/с; 81% реплик укладываются,
  проблемны короткие (<1.5 с). Режим `--sentences llm` на gemma-4-26b с `--seed 1 --temperature 0` ещё не проверен.
- **TTS** (Claude, audio.cpp, Vulkan, REPORT.md §§13–15 + оценки владельца 20.12): акцент по слуху (1–5):
  VoxCPM2 4 (акцента почти нет, но тембр слабый и режет начало/конец), Confucius4 noref 3.5 (акцента нет, ударения
  неправильные), Higgs v3 3, FishAudioS2Pro 2, Qwen3-TTS 1, CosyVoice3 1, Drama3Small 0. `--language ru` исправил
  CER у Qwen3 (21.7%→4.5%), но не акцент. Автоматические метрики для последних прогонов НЕ посчитаны
  (`results/tts_eval/scores.json` = `{}`).
- **Вывод по TTS**: ни одна модель пока не даёт «русский без акцента + голос персонажа» одновременно.
  План Б (не проверен): русская речь VoxCPM2 + конверсия тембра (seed_vc, vevo2, задача `vc` у CosyVoice3)
  либо LoRA VoxCPM2 на 5–10 минутах аудио персонажа.

## Открытые вопросы / блокеры
1. **Word-timing benchmark** (GPT-линия): `reference/word_timing/scene3_word_timing_annotations.csv` — 90 слов
   (60 представительных + 30 сложных), все `pending`. Нужна ручная разметка владельца (Audacity/Praat по
   `samples/fmv_0391_channel03.wav`, начало/конец слова, tolerance 30/50/100 мс). После начала разметки НЕ
   перегенерировать CSV и НЕ перезапускать alignment. Первые 10–15 слов — пилот. Блокирует выбор способа
   подгонки TTS по времени.
2. **TTS matrix**: два варианта упали из-за ошибок скрипта (исправлены в этой ветке, см. ниже). Остальные новые
   варианты (drama3_small, fish_audio_s2_pro, confucius4_noref, higgs_noref, voxcpm2_noref) без автоматических метрик.
3. **L019/L020**: владелец считает, что говорит один человек; метки speaker_3/speaker_2. Отдельная проверка
   диаризации, не смешивать с word-timing.
4. **Порог реестра не калиброван**; нужна четвёртая размеченная сцена как итоговый экзамен (диаризация + реестр).
5. **Способ возврата дубляжа в игру/видео** — решение владельца не принято.
6. `SUPRAVOICE_EXPERIMENT_LEDGER.csv` устарел: строка verified_enrollment всё ещё «awaiting local execution»,
   хотя результаты уже есть в gpt-ветке.
7. `history_of_creating.txt` содержит первые ~980 КБ дважды (дубликат при экспорте). Читать без повторов.

## Что сделано в ветке assistant/dev (21.12.2026)
- `scripts/supravoice_tts_generate_audiocpp.py` — копия из `claude/word-turn-diarization` без изменений (зависимость matrix).
- `scripts/supravoice_tts_matrix.py` — копия из claude-ветки с двумя исправлениями по текущим model_specs
  audio.cpp (0xShug0/audio.cpp, проверено 21.12.2026):
  1. `cosyvoice3_cross`: убран `--language ru` (`--language ""`). У CosyVoice3 нет опции `language` — прошлый прогон
     упал на всех 19 строках: `unknown CosyVoice3 request option: language`. Шаблон `cross_lingual` сохранён.
  2. `qwen3_noref`: добавлен `--request-option x_vector_only_mode=true`. Без него runtime отклоняет все строки:
     `Qwen3 voice clone ICL mode requires reference text`. Клонирование только по голосу у Qwen3 включается этим
     флагом (model_specs/qwen3_tts.json). Если локальная сборка audio.cpp старее и не знает опцию — обновить audio.cpp.
- Этот handoff и `history_updates/2026-12-21_assistant_branch_review.md`.

## Что дальше (приоритеты)
1. **Владелец, вручную**: разметить первые 10–15 слов в word-timing CSV → пуш → прогнать
   `python scripts\supravoice_evaluate_word_timing.py --annotations reference\word_timing\scene3_word_timing_annotations.csv --alignment results\alignment\scene3_whisperx_alignment_reviewed.json --output results\word_timing_benchmark\scene3_evaluation.json --tolerances 0.03 0.05 0.10`.
   Остальные слова — когда удобно. Это независимая проверка границ для подгонки озвучки.
2. **Владелец, локальный прогон TTS**: скопировать исправленный matrix из этой ветки в `C:\SupraVoice_Benchmark`
   (checkout claude-ветки), удалить старые `_errors.log` в `results/tts_eval/cosyvoice3_cross` и `qwen3_noref`, затем:
   `python scripts\supravoice_tts_matrix.py --cli C:\audiocpp\audiocpp_cli.exe --models-root C:\audiocpp\models --only cosyvoice3_cross qwen3_noref`
   (готовые wav других вариантов пропускаются). Потом `supravoice_tts_benchmark.py` по всем новым вариантам и
   слепое прослушивание 8 реплик на модель (акцент/голос/обрезание). Пуш результатов.
3. **Если акцент остаётся**: план Б — конверсия голоса. Отдельный эксперимент: русская речь VoxCPM2 (без клонирования)
   → перенос тембра персонажа через seed_vc / vevo2 / `vc` CosyVoice3. Новые файлы, существующие не править.
   Альтернатива: LoRA VoxCPM2 на 5–10 минутах аудио персонажа.
4. **Проверить `--sentences llm`** на gemma-4-26b (`--seed 1 --temperature 0`) против прогона без флага (Claude-линия).
5. **Четвёртая сцена** как итоговый экзамен диаризации и реестра; калибровка порога только после неё.
6. **L019/L020**: отдельная проверка групп говорящих (не timing).
7. Обновить ledger и решить судьбу слияния веток — по решению владельца.

## Как начать новый чат с ассистентом
Вставить: «Мы делаем SupraVoice. Репозиторий https://github.com/Zh09-hak/SupraVoice, ветка assistant/dev.
Прочитай docs/ASSISTANT_HANDOFF.md, NEXT_PHASE_PLAN.md, history_updates/ и продолжай с раздела "Что дальше".
Из claude/word-turn-diarization полезны docs/CLAUDE_HANDOFF.md и results/embedding_benchmark/REPORT.md.
Отвечай по-русски. Работай только в assistant/dev, в другие ветки не пиши.»
