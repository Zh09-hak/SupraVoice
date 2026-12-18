# SupraVoice

**[Русский](#russian) | [English](#english)**

> **© 2026 Zhores Hakobyan (Zh09-hak). Все права защищены. / All rights reserved.**
> Не open source. Лицензия на использование не предоставляется. / Not open source. No license is granted.

---

<a id="russian"></a>
# Русская версия

## О проекте

SupraVoice — будущая программа нейросетевого дубляжа видеоигр на русский язык. Проект находится на стадии исследований: транскрипция, выравнивание реплик и сравнение моделей определения говорящих. Готового продукта пока нет.

| Путь | Содержимое |
|---|---|
| `scripts/` | транскрипция, выравнивание, диаризация, оценка |
| `results/`, `reference/` | результаты экспериментов и эталонная разметка |
| `stage02/`, `stage03/`, `tools/` | проверка оборудования и анализ аудио |
| `history_of_creating.txt` | история создания проекта |

## Универсальная архитектура

SupraVoice проектируется прежде всего для локализации разных видеоигр и их аудиоресурсов — диалогов, игровых кат-сцен и записанного геймплея. Три текущие сцены Mafia III — только исследовательские regression fixtures; ядро не должно зависеть от их названий, персонажей, длительности, формата или номера аудиоканала.

Общие компоненты вынесены в `supravoice/`:
- `audio.py` — загрузка и resampling аудио с обязательным явным выбором канала или downmix для multichannel источников;
- `media.py` — FFmpeg/ffprobe demuxer для аудио- и видеоконтейнеров с явным выбором аудиопотока;
- `embeddings.py` — проверенное извлечение и L2-нормализация векторов говорящих;
- `segmentation.py` — перевод word timestamps в utterance intervals с настраиваемыми паузами и пунктуацией;
- `clustering.py` — cosine-distance clustering и двухэтапная группировка;
- `transcripts.py` — correction manifests по стабильному `line_id`, проверка ожидаемого исходного текста и безопасный экспорт CSV;
- `speakers.py` — канонические speaker ID и точные aliases без неявного fuzzy matching;
- `project.py` — versioned project profiles и разрешение относительных путей;
- `adapters/` — общие контракты ASR/alignment/embeddings, word-source loaders, Parakeet/Sherpa реализации и backend factories;
- `registry.py` / `registry_pipeline.py` — versioned speaker registry и консервативная cross-scene идентификация.

Пример универсального запуска коррекции:

```powershell
python scripts/supravoice_apply_text_corrections.py --input path\to\dialogue.csv --corrections path\to\corrections.json --output path\to\dialogue_corrected.csv
```

Спецификация игровых data contracts, project profile, адаптеров ASR/alignment/embeddings и правил оценки находится в [docs/UNIVERSAL_ARCHITECTURE.md](docs/UNIVERSAL_ARCHITECTURE.md). Для multichannel источников скрипты требуют явно указать `--channel 2` (нулевая индексация) либо `--downmix mean`. Для контейнеров с несколькими аудиодорожками укажи `--audio-stream-index N`; посмотреть доступные дорожки можно через `python scripts/supravoice_probe_media.py --input path/to/video.mkv`. Для ручной синхронизации задай `media.time_offset_seconds` в `project.json`: `start_time` потока FFmpeg и дополнительное смещение будут учтены в экспортируемых таймкодах. Ядро должно получать scene/audio/model settings извне; игровые данные и эталонные метки не являются настройками по умолчанию.

### Project profile

Настройки локализации конкретной игры хранятся в JSON-конфигурации. Шаблоны: `examples/project.template.json`, `examples/speaker_catalog.template.json` и `examples/transcript_corrections.template.json`. Скопируй каталог/манифест в папку конкретного проекта и заполни собственными данными.

Проверка конфигурации:

```powershell
python scripts/supravoice_validate_project.py --config path\to\project.json
```

Запуск генератора диалогового сценария по конфигурации:

```powershell
python scripts/supravoice_dub_script.py scan --config path\to\project.json --scene scene_001
# После проверки *_groups.csv вручную закрепить группу за персонажем:
python scripts/supravoice_dub_script.py enroll --config path\to\project.json --name "speaker_3=Example Speaker"
```

Registry v2 хранит точный профиль модели и preprocessing, не смешивает несовместимые embeddings и требует настроенных порога и margin для автоматического присвоения личности. Без калиброванного порога система только ранжирует кандидатов; группы закрепляются за персонажами вручную через `enroll`.

Путь к игровому аудиоисточнику, языки, audio channel policy, ASR backend, speaker embedding model, segmentation и clustering берутся из профиля. Параметры CLI можно использовать для переопределения настроек. Основной dialogue scan использует общий adapter API. Рабочие word-source варианты сейчас: Sherpa-ONNX Parakeet, загрузчик WhisperX alignment JSON и предварительно подготовленные word timestamps; рабочий embedding adapter — Sherpa-ONNX. JSON loader для WhisperX читает готовые alignment timestamps, но сам WhisperX aligner пока не запускает. Другие модели подключаются отдельным adapter без изменения downstream-логики.

### Проверки

Core tests не требуют игровых WAV или скачивания голосовых моделей. Для Parakeet и Sherpa-ONNX локально установи optional dependency:

```powershell
python -m pip install -e ".[sherpa]"
python -m unittest discover -s tests -v
```

Для проверки настоящего ONNX runtime и запуска моделей на локальном игровом аудио см. [docs/LOCAL_RUNTIME_VALIDATION.md](docs/LOCAL_RUNTIME_VALIDATION.md). Первый реальный запуск Parakeet и ERes2Net успешно завершён; обезличенная техническая сводка находится в [results/runtime_validation/local_model_smoke_test_2026-12-18.json](results/runtime_validation/local_model_smoke_test_2026-12-18.json).

GitHub Actions запускает синтетические core tests на рабочей ветке и в pull request. Они дополняются локальной проверкой реальных моделей; успешный smoke test не заменяет оценку качества на полной сцене.

### Ручная проверка персонажей

Автоматические группы не всегда совпадают с реальными персонажами: один голос может оказаться разделён на несколько групп. Перед добавлением в реестр прослушай репрезентативные фрагменты:

```powershell
python scripts/supravoice_export_speaker_review.py --config project.json --input output/game_scene_001_dub_script.csv
```

Клипы и лист проверки создаются в `work/speaker_review/`. Заполни `display_name`, при необходимости `merge_with_groups`, и отметь проверенные группы. Инструкция: [docs/SPEAKER_REVIEW.md](docs/SPEAKER_REVIEW.md).

Для нескольких групп одного подтверждённого персонажа используй объединённую запись при enrollment:

```powershell
python scripts/supravoice_dub_script.py enroll --config project.json --scene game_scene_001 --name "speaker_3+speaker_8=Donovan"
```

Групповые embeddings объединяются с весом по длительности речи. Registry v2 сохраняет происхождение каждой операции и не позволяет повторно зачислить уже использованную группу.

## Правовые условия

### 1. Определения
**Автор** — Zhores Hakobyan (Zh09-hak). **Материалы** — код, скрипты, документация, архитектура в её конкретном выражении, разметка, результаты экспериментов, история разработки и иные объекты в репозитории, права на которые принадлежат Автору, включая все версии и историю коммитов. **Результаты** — любые реплики, голоса, звуки, дубляж, тексты, данные и модели, созданные с использованием Материалов.

### 2. Исследовательское назначение
Репозиторий и всё его содержимое используются Автором исключительно в исследовательских и экспериментальных целях для разработки будущей программы. Тестовые аудиофрагменты, транскрипции и иные материалы третьих лиц включены только для проверки технологии и не предназначены для прослушивания, распространения, коммерческого или какого-либо иного использования. Исследовательское назначение не даёт третьим лицам никаких прав.

### 3. Отсутствие лицензии
Все права, прямо не предоставленные настоящими условиями, сохраняются за Автором. Публичный доступ, скачивание или форк не означают передачу прав или разрешение на использование, в том числе подразумеваемое. Права охраняются законом независимо от того, прочитал ли и принял ли пользователь эти условия.

### 4. Запрещённые действия
Без предварительного письменного разрешения Автора запрещается полностью или частично, в коммерческих и некоммерческих целях:

1. запускать и использовать Материалы;
2. копировать, изменять, переводить, перерабатывать, декомпилировать их или создавать производные произведения, в том числе с помощью AI-инструментов и переносом кода на другой язык программирования;
3. включать их в другие проекты, продукты и сервисы;
4. распространять, публиковать, продавать, сдавать в аренду, сублицензировать или предоставлять как сервис;
5. создавать Результаты, а также публиковать, распространять или монетизировать их;
6. использовать Материалы и Результаты для обучения, дообучения или оценки AI-моделей и для составления датасетов;
7. удалять или изменять сведения об авторстве, выдавать Материалы за свои.

### 5. Исключения
Условия не ограничивают:
- права, предоставленные GitHub и его пользователям по [GitHub Terms of Service](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service), включая просмотр и форк средствами GitHub; форк остаётся связанным настоящими условиями;
- использование, прямо разрешённое применимым законом;
- чтение и анализ репозитория AI-ассистентами по поручению Автора.

### 6. Материалы третьих лиц
Права на игры (включая Mafia III), их аудио, тексты, персонажей, названия и голоса актёров принадлежат соответствующим правообладателям. Автор не заявляет на них прав, не связан с правообладателями и не действует от их имени. Сторонние модели, библиотеки и инструменты распространяются по собственным лицензиям. Настоящие условия не дают никаких прав на материалы третьих лиц.

### 7. Ответственность за нарушение
Нарушение условий может являться нарушением авторских прав. Автор вправе требовать прекращения нарушения, удаления или изъятия Материалов и незаконных копий, направить жалобу на удаление контента (включая DMCA) и обратиться в суд. Статья 66 Закона Республики Армения «Об авторском праве и смежных правах» от 15 июня 2006 г. предусматривает, в частности, признание прав, пресечение нарушения, возмещение убытков с упущенной выгодой или компенсацию в двойном размере вознаграждения и публикацию судебного решения за счёт нарушителя. В случаях, предусмотренных законом, возможна административная или уголовная ответственность. Отсутствие немедленных действий Автора не является отказом от прав.

### 8. Вклад третьих лиц
Pull request и иной вклад принимаются только по отдельному письменному соглашению с Автором. Отправка вклада сама по себе не обязывает Автора принять его и не создаёт соавторства по договорённости.

### 9. Отказ от гарантий
Материалы предоставляются для просмотра «как есть», без каких-либо гарантий. В пределах, допускаемых законом, Автор не несёт ответственности за вред, возникший из доступа к ним или их использования, особенно несанкционированного. Лицо, использующее Материалы в нарушение условий, само отвечает за последствия, включая претензии правообладателей.

### 10. Применимое право
Применяется право Республики Армения, споры передаются в компетентные суды Республики Армения, если иное не предусмотрено обязательными нормами закона или международными договорами. Недействительность отдельного положения не затрагивает остальные. При расхождении языковых версий преимущество имеет русская.

### 11. Разрешения
Разрешение действительно только в письменной форме от Автора. Связь: [@Zh09-hak](https://github.com/Zh09-hak).

---

<a id="english"></a>
# English version

## About

SupraVoice is a future application for AI dubbing of video games into Russian. It is at the research stage: transcription, line alignment and comparison of speaker diarization models. There is no finished product yet.

| Path | Contents |
|---|---|
| `scripts/` | transcription, alignment, diarization, evaluation |
| `results/`, `reference/` | experiment results and reference annotations |
| `stage02/`, `stage03/`, `tools/` | hardware checks and audio analysis |
| `history_of_creating.txt` | development history |

## Universal architecture

SupraVoice is primarily designed for localizing different video games and their audio assets, including dialogue, in-game cutscenes, and recorded gameplay. The three current Mafia III scenes are research regression fixtures only; the core must not depend on their filenames, characters, duration, format, or channel number.

Reusable components live in `supravoice/`:
- `transcripts.py` applies correction manifests by stable `line_id`, validates expected source text, and safely exports CSV;
- `speakers.py` resolves canonical speaker IDs and exact aliases without implicit fuzzy matching;
- `audio.py` loads and resamples audio, requiring an explicit channel selection or downmix policy for multichannel sources.

See [docs/UNIVERSAL_ARCHITECTURE.md](docs/UNIVERSAL_ARCHITECTURE.md) for the universal data contracts, project profiles, model adapters and evaluation principles. For multichannel sources, pass an explicit `--channel 2` (zero-based) or `--downmix mean`. For containers with multiple audio streams, pass `--audio-stream-index N`; inspect available streams with `python scripts/supravoice_probe_media.py --input path/to/video.mkv`. For manual synchronization, set `media.time_offset_seconds` in `project.json`; FFmpeg stream `start_time` and the additional offset are included in exported timestamps. Scene/audio/model settings must be supplied as configuration; game-specific annotations are never core defaults.

Core tests do not require game WAV files or downloaded models. Install the optional Sherpa runtime only when you want to run the local Parakeet and speaker-embedding adapters:

```powershell
python -m pip install -e ".[sherpa]"
python -m unittest discover -s tests -v
```

For a real local ONNX runtime check, see [docs/LOCAL_RUNTIME_VALIDATION.md](docs/LOCAL_RUNTIME_VALIDATION.md). A first real Parakeet and ERes2Net run has succeeded; a sanitized technical summary is stored in [results/runtime_validation/local_model_smoke_test_2026-12-18.json](results/runtime_validation/local_model_smoke_test_2026-12-18.json).

### Project profile

Project-specific settings are stored in JSON. Templates: `examples/project.template.json`, `examples/speaker_catalog.template.json`, and `examples/transcript_corrections.template.json`. Copy them into the new project's folder and fill them with project-owned values.

Validate a profile:

```powershell
python scripts/supravoice_validate_project.py --config path\to\project.json
```

Run the dialogue script builder from a project profile:

```powershell
python scripts/supravoice_dub_script.py scan --config path\to\project.json --scene scene_001
```

Game-audio source path, languages, audio channel policy, ASR backend, embedding model, segmentation and clustering are loaded from the profile. CLI arguments can override profile values. The dialogue scan uses common model-adapter contracts. Runnable word sources today are Sherpa-ONNX Parakeet, a loader for completed WhisperX alignment JSON, and precomputed word timestamps; the current speaker-embedding adapter is Sherpa-ONNX. The WhisperX loader consumes alignment output; it does not launch WhisperX itself. Other backends can be added without changing downstream pipeline logic.

### Manual speaker review

Automatic diarization groups do not always correspond one-to-one with real characters. A single voice can be split into several groups. Listen to representative samples before enrolling identities:

```powershell
python scripts/supravoice_export_speaker_review.py --config project.json --input output/game_scene_001_dub_script.csv
```

Clips and an editable review sheet are written under `work/speaker_review/`. Fill in `display_name`, optionally record `merge_with_groups`, and mark reviewed groups. See [docs/SPEAKER_REVIEW.md](docs/SPEAKER_REVIEW.md).

To enroll several confirmed groups as the same character:

```powershell
python scripts/supravoice_dub_script.py enroll --config project.json --scene game_scene_001 --name "speaker_3+speaker_8=Donovan"
```

Group embeddings are combined with speech-duration weighting. Registry v2 preserves source-group provenance and prevents a group from being enrolled twice.

## Legal terms

### 1. Definitions
**Author**: Zhores Hakobyan (Zh09-hak). **Materials**: code, scripts, documentation, the architecture as specifically expressed, annotations, experiment results, development history and other items in this repository in which the Author holds rights, including all versions and the commit history. **Outputs**: any lines, voices, sounds, dubbing, text, data or models created using the Materials.

### 2. Research purpose
The Author uses this repository and all of its contents solely for research and experimentation toward a future program. Third-party test audio, transcripts and other material are included only to test the technology and are not intended for listening, distribution, commercial or any other use. The research purpose grants no rights to anyone else.

### 3. No license
All rights not expressly granted here are reserved. Public availability, downloading or forking does not transfer any right or grant any permission, express or implied. These rights are protected by law whether or not a person has read or accepted these terms.

### 4. Prohibited acts
Without the Author's prior written permission, you may not, in whole or in part, for commercial or non-commercial purposes:

1. run or use the Materials;
2. copy, modify, translate, adapt, decompile or create derivative works of them, including with AI tools or by porting the code to another programming language;
3. incorporate them into other projects, products or services;
4. distribute, publish, sell, rent, sublicense or offer them as a service;
5. create Outputs, or publish, distribute or monetize them;
6. use the Materials or Outputs to train, fine-tune or evaluate AI models or to build datasets;
7. remove or alter authorship notices, or present the Materials as your own.

### 5. Exceptions
These terms do not restrict:
- rights granted to GitHub and its users under the [GitHub Terms of Service](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service), including viewing and forking through GitHub; forks remain subject to these terms;
- uses expressly permitted by applicable law;
- reading and analysis of the repository by AI assistants at the Author's direction.

### 6. Third-party material
Rights in games (including Mafia III), their audio, text, characters, names and actors' voices belong to their respective owners. The Author claims no rights in them, is not affiliated with those owners and does not act on their behalf. Third-party models, libraries and tools are governed by their own licenses. These terms grant no rights in third-party material.

### 7. Violations
Violating these terms may constitute copyright infringement. The Author may demand that the infringement stop and that Materials and unlawful copies be removed or seized, file takedown notices (including under the DMCA) and go to court. Article 66 of the Law of the Republic of Armenia on Copyright and Related Rights of 15 June 2006 provides, among other remedies, for recognition of rights, prevention of infringement, damages including lost profit or compensation of double the royalty, and publication of the judgment at the infringer's expense. Administrative or criminal liability may apply where the law so provides. Delay in enforcement is not a waiver.

### 8. Contributions
Pull requests and other contributions are accepted only under a separate written agreement with the Author. Submitting a contribution does not oblige the Author to accept it and does not by agreement make the contributor a co-author.

### 9. Disclaimer
The Materials are made available for viewing "as is", without warranty of any kind. To the extent permitted by law, the Author is not liable for any harm arising from access to or use of them, especially unauthorized use. Anyone using the Materials in breach of these terms bears responsibility for the consequences, including claims by rights holders.

### 10. Governing law
The law of the Republic of Armenia applies and disputes go to the competent courts of the Republic of Armenia, unless mandatory law or international treaties provide otherwise. If any provision is invalid, the rest remain in force. If the language versions differ, the Russian version prevails.

### 11. Permissions
Permission is valid only if given by the Author in writing. Contact: [@Zh09-hak](https://github.com/Zh09-hak).
