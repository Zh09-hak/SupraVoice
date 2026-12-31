# SupraVoice — Universal Architecture and Data Contracts

## Design objective

SupraVoice is intended to become a reusable video-game localization and dubbing pipeline for different game titles and their audio assets, not a collection of scripts tied to one game or a fixed set of WAV files.

The three existing Mafia III scenes are regression fixtures for research. They are not assumptions that belong in the core implementation. A new game project should work by supplying a project profile, game-audio sources, optional speaker/reference data, and model adapters.

## Core principles

1. **No scene-specific assumptions in reusable code.** Core modules must not hardcode file names, scene IDs, character names, channel numbers, sample durations, or dataset paths.
2. **Configuration instead of edits.** Per-project settings belong in manifests: audio channel selection, language, ASR backend, embedding model, segmentation thresholds, speaker catalog, correction manifests, and output paths.
3. **Adapters around models.** Whisper, Parakeet, WhisperX, NeMo, pyannote, ERes2Net, or a later model should be replaceable behind common input/output contracts.
4. **Stable IDs.** Every scene, line, speaker, asset, and generated audio file needs a stable identifier. Display names and filenames are metadata, not identity keys.
5. **Preserve provenance.** Keep original ASR text, corrected text, timing source, model/version, preprocessing, source asset and channel metadata.
6. **Unknown is valid.** Uncertain speaker identity, overlapping speech, incomplete text, and low-confidence timing must remain explicit states.
7. **Evaluate without leakage.** Reference labels may be used for evaluation and human review, not fed into inference or automatic speaker matching.

## Project profile

The version-1 JSON profile template is `examples/project.template.json`; generic speaker and correction manifests are in `examples/speaker_catalog.template.json` and `examples/transcript_corrections.template.json`. Validate it with:

```powershell
python scripts/supravoice_validate_project.py --config path\to\project.json
```

The current dialogue-script builder can load the profile directly:

```powershell
python scripts/supravoice_dub_script.py scan --config path\to\project.json --scene scene_001
```

The profile declares a stable project ID, source/target languages, media path, optional absolute ffprobe audio-stream index, sample-rate and explicit channel policy, ASR backend/model, speaker embedding backend/model, segmentation and clustering parameters, optional registry matching, and output paths. Relative paths resolve from the directory containing the project JSON. CLI arguments override profile values. The current Parakeet ASR adapter requires 16 kHz input. The speaker-embedding adapter uses the sample rate recorded in the project profile and refuses an interval call at a mismatched rate.

The reusable validator does not assume a particular game. The dialogue scan supports Sherpa-ONNX Parakeet, a loader for completed WhisperX alignment JSON, and precomputed word timestamps; speaker embeddings currently use Sherpa-ONNX. Live forced alignment is exposed separately through the optional WhisperX adapter and the supravoice_force_align.py CLI. A profile may describe future adapters, but the runtime rejects backends that are not yet implemented instead of pretending they work.

## Project layout

A future project can follow this structure:

```text
project/
  project.json
  media/
    game_scene_audio.*
  reference/
    speaker_catalog.json
    corrections/
      <scene_id>.json
    annotations/
      <scene_id>.csv
  models/                 # local, ignored by Git
  work/
    audio/
    transcripts/
    embeddings/
  output/
    dialogue/
    translations/
    voice/
    mixes/
```

The repository's `scripts/`, `supravoice/`, `tests/`, and `docs/` contain reusable implementation. The current audio loader covers libsndfile-compatible formats; an FFmpeg adapter can be added for formats outside that decoder's support. The `reference/` manifests are examples or project-specific data; they must not be imported as global defaults.

## Canonical dialogue row

CSV is convenient for manual review, while JSONL is better for nested metadata. Either format should represent at least:

| Field | Meaning |
|---|---|
| `project_id`, `scene_id` | Stable project and scene identifiers |
| `line_id` | Stable utterance identifier within the project |
| `start`, `end` | Time in seconds on the original game-audio timeline |
| `source_language` | Language of the recognized dialogue |
| `timestamp_source` | ASR, alignment or precomputed word source |
| `timing_quality` | Timing provenance, such as approximate token timestamps or forced alignment |
| `asr_backend`, `asr_model_id` | Provider and model responsible for the recognized/loaded words |
| `text` | Effective text shown to downstream stages |
| `source_text` | Original ASR hypothesis |
| `corrected_text` | Human-reviewed text, when available |
| `speaker_id` | Canonical speaker ID or empty/unknown |
| `speaker_label` | Human-readable display label |
| `confidence`, `review_status` | Confidence and review provenance |
| `overlap_status` | None, overlap, or unresolved |
| `language` | Language code for the text |

A line ID must remain stable when the transcript is corrected. Re-running ASR can create new candidates, but it must not silently rewrite a human-reviewed line.

## Transcript correction manifest — schema version 1

Corrections are stored separately from ASR output and target stable IDs. Each approved correction must include the exact source text expected by the manifest. The tool fails closed if the source has changed or the ID is missing.

```json
{
  "schema_version": 1,
  "scene_id": "scene_001",
  "language": "en",
  "corrections": [
    {
      "line_id": "scene_001_L001",
      "expected_text": "Original ASR text",
      "corrected_text": "Reviewed text",
      "status": "approved"
    }
  ]
}
```

Supported statuses: `approved`, `pending`, and `rejected`. Only approved corrections are applied. The engine is idempotent and keeps both source and corrected text.

Apply to any dialogue CSV:

```powershell
python scripts/supravoice_apply_text_corrections.py `
  --input path/to/dialogue.csv `
  --corrections path/to/corrections.json `
  --output path/to/dialogue_corrected.csv
```

Optional `--id-field`, `--text-field`, `--scene-id`, and `--report` allow other table schemas without changing code.

## Canonical speaker catalog — schema version 1

Speaker identities are project metadata, independent of embedding models and display spelling.

```json
{
  "schema_version": 1,
  "speakers": [
    {
      "speaker_id": "speaker_0001",
      "display_name": "Example Speaker",
      "aliases": ["Example Alias"]
    }
  ]
}
```

Speaker IDs must be stable and unique. Aliases use exact normalized matching (case and whitespace normalization only); fuzzy matching is intentionally not used. Colliding aliases are validation errors. An unknown or unmapped display label produces an empty canonical ID, not a guessed identity.

Embedding registries must additionally record model identifier/revision, embedding dimension, sample rate, channel/preprocessing policy, and enrollment provenance. Embeddings from incompatible model/preprocessing profiles must never be averaged together.

Timeline offsets are preserved separately from local waveform indices. FFmpeg stream `start_time` is recorded as the base offset, and `media.time_offset_seconds` can add a manually reviewed synchronization correction. The exported RTTM and dialogue CSV use the original source-media timeline; embedding extraction continues to use the zero-based extracted waveform timeline.

## Model-aware speaker registry — schema version 2

`supravoice/registry.py` provides a separate registry format for verified voice enrollment. It stores a fixed model profile (backend, model ID, revision, embedding dimension, sample rate, L2 normalization and preprocessing profile ID), canonical speaker IDs, duration-weighted centroids, total enrolled speech seconds, sample counts, scene/asset provenance and sample intervals.

The registry rejects model/preprocessing mismatches. Its matcher returns ranked candidates, top score and runner-up margin. Without an explicitly calibrated similarity threshold it returns `uncalibrated` and never assigns a speaker ID. With a threshold it can still return `unknown` or `ambiguous`.

Template: `examples/speaker_registry.v2.template.json`.

Registry v2 is now connected to the universal `supravoice_dub_script.py` workflow when a project profile is supplied. The `scan` command loads the model-aware registry, records the top candidate and margin, and assigns a canonical speaker ID only when both a calibrated similarity threshold and minimum margin are configured. Without a calibrated threshold it returns `uncalibrated`; low-duration groups remain `too_little_speech`; ambiguous and unknown results remain unassigned. The `enroll` command accepts only human-approved groups, resolves display names through the project's canonical speaker catalog, verifies model/preprocessing compatibility, and records scene/asset/group provenance. Repeated enrollment of the same source group is rejected.

The existing research `results/dub/registry.json` and its outputs remain legacy development fixtures. They are not automatically migrated or overwritten. A new project should configure `diarization.registry.file` (default template: `reference/speaker_registry.v2.json`) and use the v2 enrollment command:

```powershell
python scripts/supravoice_dub_script.py scan --config project.json
# Inspect *_groups.csv and listen to the suggested voice groups.
python scripts/supravoice_dub_script.py enroll --config project.json --name "speaker_3=Example Speaker"
# Set a calibrated match_score_threshold in project.json before enabling automatic naming.
```

## Audio ingestion contract

The reusable loader is `supravoice/audio.py`. It supports formats decodable by libsndfile, resamples with polyphase resampling, and returns mono float32 plus a source manifest. `supravoice/media.py` adds an optional FFmpeg/ffprobe demux path for audio and video containers (MP4, MKV, and other FFmpeg-supported formats). For multi-channel files it deliberately requires an explicit zero-based channel selection or `downmix='mean'` policy; it never silently averages channels.

The generic model primitives are separated into `embeddings.py`, `segmentation.py`, and `clustering.py`. The active diarization and dubbing-script CLIs import these primitives directly; they no longer obtain reusable embedding logic from the dataset-specific benchmark module.

Example CLI flags on the current scan/diarization entry points:

```powershell
# Select the third channel (zero-based index 2)
--channel 2

# Or explicitly average all channels
--downmix mean
```

The ingest stage should preserve the untouched source and emit normalized derivatives with a manifest containing:

- original path, checksum, duration, sample rate, channel count, codec and bit depth;
- chosen channel or downmix policy, explicitly configured per source;
- resampling method and target sample rate;
- time offset, if any, introduced by extraction or preprocessing;
- derivative path and transformation version.

Never assume channel 3 is the dialogue channel. Channel selection is a project/source configuration decision. Do not average channels unless the source layout has been inspected. If a video/audio container has multiple language or mix streams, inspect it first with `scripts/supravoice_probe_media.py` and set `media.audio_stream_index` or `--audio-stream-index` explicitly. The FFmpeg adapter only selects/extracts an audio stream; channel selection/downmix still happens separately in `audio.py`.

## Model adapter contracts

Runtime contracts are implemented in `supravoice/adapters/contracts.py`:

- `ASRAdapter`: mono float audio + sample rate + optional language → `WordTranscript`;
- `AlignmentAdapter`: mono float audio + reviewed text + language → `WordTranscript`;
- `EmbeddingAdapter`: mono float audio + interval → an L2-normalized vector;
- `WordRecord` and `WordTranscript`: normalized word-level timestamps, model identity, source kind, timing quality and provenance.

`supravoice/adapters/factory.py` selects the currently implemented backends. The main dialogue scan uses these factories instead of importing vendor SDKs directly.

### Current word-source implementations

| Backend | Runtime behavior | Timing status |
|---|---|---|
| `sherpa_parakeet` | Runs the Parakeet transducer through Sherpa-ONNX | Token starts with estimated token ends (`approximate_token_end`) |
| `whisperx_alignment` | Loads an existing WhisperX alignment JSON export | Forced-alignment timestamps |
| `precomputed_words` | Loads normalized external word timestamps | Uses timing quality supplied by the source file contract |

The WhisperXAlignmentLoader remains a result loader. Live model inference is implemented separately by WhisperXForcedAlignmentAdapter in supravoice/adapters/whisperx.py. It takes owner-supplied text and a mono 16 kHz waveform, loads a language-specific WhisperX alignment model lazily, and returns normalized WordTranscript output. WhisperX is optional and is not imported by the Parakeet/ERes2Net path. The adapter does not run ASR or change text. Its CLI output preserves the stable input line_id and can be loaded by WhisperXAlignmentLoader.

The CLI is scripts/supravoice_force_align.py. It reads the standard dub-script CSV columns line_id, start, end, and text (or a matching JSON manifest), keeps timestamps on the same extracted-audio timebase as the input, records unaligned words, and flags overlapping source windows. See docs/WHISPERX_FORCED_ALIGNMENT.md for installation and use. Real-model local validation is pending; CI uses mocked WhisperX responses and does not download alignment weights.

### Speaker embedding implementation

`SherpaOnnxSpeakerEmbeddingAdapter` wraps the current ONNX extractor and uses the shared interval-validation and L2-normalization implementation. The `sherpa-onnx` package is optional and imported only when this adapter is instantiated; synthetic core tests do not download or require voice models.

### Adding another model

An implementation should satisfy the appropriate Protocol in `contracts.py`, convert its vendor-specific output into `WordTranscript` or a normalized embedding, and register its backend in `factory.py`. Downstream segmentation, clustering, registry, transcript corrections and exports should not need model-specific branches.

### Audio and embedding eligibility

Input: an audio interval and a declared preprocessing profile.

Output: a normalized embedding plus model ID, revision, dimension, duration, and eligibility flags. Very short, overlapping, noisy, or music-dominated segments should be marked rather than silently treated as normal enrollment samples.

### Diarization adapter

Input: utterance intervals and embeddings.

Output: anonymous local cluster IDs, similarity/assignment metadata, confidence, and overlap/abstention states. It must not receive the evaluation speaker labels.

### Translation and voice generation

Translation keeps source text and translated text as separate fields, with review status. TTS outputs are assets linked to a line ID and speaker ID, with model/voice profile, duration, and generation parameters. Audio fitting is a later stage; never overwrite the source recording.

## Word-boundary evaluation

The reusable word-boundary evaluator is in supravoice/evaluation/word_timing.py. It compares aligned word intervals with independently annotated reference boundaries, matches by stable line ID and word index, verifies token text, and reports boundary error and coverage. The Scene 3 annotation sheet is a project-specific development fixture, not a universal default. See docs/WORD_TIMING_BENCHMARK.md.

## Evaluation strategy

- Separate development data from held-out scenes/projects.
- Prefer scene-level or project-level holdouts over random utterance splits.
- Report diarization quality, speaker identity matching, ASR quality, timing quality, coverage, abstentions, and overlaps separately.
- Report both conditional quality and end-to-end quality with unassigned segments retained.
- Similarity scores are not probabilities until calibrated on representative held-out data.
- Keep manual review, model predictions, and production speaker assignments as distinct data sources.

## Current development fixture

The existing three scenes are retained to catch regressions in the current models and to investigate different recording/speaker conditions. Their filenames, channel layouts, character names, thresholds, and annotations must not become defaults in the universal core.
