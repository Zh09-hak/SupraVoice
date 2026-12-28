# SupraVoice — передача контекста для Qwen (ветка `qwen/dev`)

Состояние на 28.12.2026. Читать вместе с `docs/CLAUDE_HANDOFF.md` и `results/embedding_benchmark/REPORT.md`
(разделы 20–24 — текущий TTS-этап). Цель проекта и правила — в CLAUDE_HANDOFF.

## Что сделано в этой сессии (28.12.2026)
1. Прочитаны handoff, протокол, отчёт (разделы 20–23), конец `claude_history.txt`. `SupraVoice_REPORT.md` из инструкции
   в репозитории нет — фактический отчёт это `results/embedding_benchmark/REPORT.md`.
2. Повторные прогоны F5 (`f5_accent_v2`, `f5_winter_v2`) уже были сгенерированы и закоммичены владельцем (HEAD `320dfe2`),
   но не оценены. Перегенерация не потребовалась.
3. Оценка одним оценщиком `scripts/supravoice_tts_benchmark.py` (GigaAM v3 + ERes2Net): v2, v1 winter, якоря
   `confucius4_clean`, `higgs_clean`. У `f5_accent` v1 только 2 файла — неполный прогон, не сравним.
4. Замер по wav подтвердил исправления из `320dfe2`: суммарная длина winter 49.2 с → 33.4 с (оригинал 32.5 с),
   тишина в начале максимум 1.00 с → 0.21 с, префикса «ка» нет, сломанная L017 исправлена.
5. Создан слепой лист: 41 клип в `results/tts_eval/blind`, лист `results/tts_eval/listening_sheet.csv`.
6. Записи: раздел 24 отчёта, строка `tts_f5_v2_eval_2026_12_28` в `SUPRAVOICE_EXPERIMENT_LEDGER.csv`.

## Результаты (объективные, подробнее в разделе 24)
| Прогон | CER | WER | Голос | Сходство | Длина речи (медиана) |
|---|---:|---:|---:|---:|---:|
| f5_accent_v2 | 1.3% | 5.4% | 19/19 | 0.46 | 0.96 |
| f5_winter_v2 | 1.8% | 5.4% | 19/19 | 0.45 | 0.96 |
| f5_winter v1 | 2.9% | 9.8% | 19/19 | 0.46 | 1.02 |
| confucius4_clean | 1.3% | 4.3% | 19/19 | 0.46 | 1.11 |
| higgs_clean | 0.0% | 4.3% | 19/19 | 0.44 | 1.12 |

Осталось проверить на слух: короткие реплики сжаты (L008, L020, L085), L085 «слушайте» → «слушать»,
L038 «права́» → «право» у всех кроме Higgs. Естественность и эмоции метрики не измеряют.

## Следующий шаг
1. Владелец слушает `results/tts_eval/blind` (41 клип), заполняет `listening_sheet.csv`
   (акцент/естественность/похожесть/эмоция 1–5), не открывая `blind_key.json` до конца. Затем сверка с ключом.
2. По итогам прослушивания — выбор F5 (accent vs winter) против Confucius4 для продакшена.
3. Далее по CLAUDE_HANDOFF: первая полностью озвученная сцена 3 (диаризация → перевод → ударения → TTS →
   подгонка длины → сведение). Подгонка под тайминг — отдельный этап (26%/21% реплик v2 длиннее 1.15).
4. Если F5 выбран: ускорение через неофициальный ROCm (сейчас CPU), при нужде RVC.

## Технические заметки
- Conda не в PATH оболочки агента. Окружения: `C:\Users\Zhores\.conda\envs\supravoice-onnx` (sherpa ASR/оценка),
  `C:\Users\Zhores\.conda\envs\f5` (F5-TTS), `stress_env`; также `C:\anaconda3\envs\supravoice-{align,whisperx,diarization,3dspeaker}`.
- Команда оценки (из корня, работает, ~2 мин):
  `C:\Users\Zhores\.conda\envs\supravoice-onnx\python.exe scripts\supravoice_tts_benchmark.py --asr-dir models\sherpa-onnx-nemo-transducer-giga-am-v3-russian-2025-12-16 --embedding models\sherpa\3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx --only <прогоны> --threads 6`
- `results/tts_eval/blind/*.wav` не закоммичены (правило: не добавлять аудио в git без явного спроса); лист и ключ — в git.
- Лог прогона: `output/tts_benchmark_f5v2.log`. Временный скрипт замера wav: `.qwen/tmp/analyze_f5_v2.py` (не в git).
