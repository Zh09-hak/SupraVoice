# SupraVoice — Universal Next Phase Plan

**Working branch:** `gpt/supravoice-next-phase`  
**Architecture objective:** a reusable dubbing pipeline for different games, video files, and audio sources.  
**Current datasets:** the three reviewed Mafia III scenes are development fixtures and regression tests only. No core module may assume their file names, character list, duration, channel layout, language, or recording conditions.

## 1. Universal design rules

1. Keep reusable code separate from project-specific media, annotations, speaker names, and correction manifests.
2. Put source-specific settings in a project profile: media paths, channel selection, language, ASR/embedding model, thresholds, speaker catalog, and output locations.
3. Use replaceable adapters for ASR, alignment, embeddings, diarization, translation, TTS, and mixing.
4. Use stable IDs for projects, scenes, utterances, speakers, and generated assets. Do not use display names or source filenames as identity keys.
5. Preserve source text, reviewed text, timestamps, model/version, preprocessing, and confidence/provenance.
6. Unknown, overlap, and low-confidence outputs are valid states. Never force an uncertain speaker into the registry.
7. Keep evaluation labels out of inference. Evaluate with held-out scenes/projects and report abstentions and coverage.

See `docs/UNIVERSAL_ARCHITECTURE.md` for the data contracts and project layout.

## 2. Reusable core now added

### Transcript correction engine

`supravoice/transcripts.py` supports arbitrary dialogue CSVs and version-1 JSON correction manifests. It requires a stable line ID and the exact source text expected by each approved correction. It is idempotent, preserves original text, records correction status, rejects duplicate/missing IDs, and fails closed on source-text drift.

CLI: `scripts/supravoice_apply_text_corrections.py`.

### Canonical speaker IDs

`supravoice/speakers.py` maps project-defined display labels and aliases to stable canonical IDs. It uses exact normalized alias matching, detects collisions, preserves original labels, and leaves unknown/unmapped labels unresolved.

### Model-aware speaker registry v2

`supravoice/registry.py` now supplies a versioned registry keyed by canonical speaker IDs. It stores exact embedding-model and preprocessing metadata, duration-weighted embedding sums/centroids, enrollment samples and provenance. Matching requires an explicit threshold; with no calibrated threshold it only ranks candidates and returns `uncalibrated`, never a guessed identity. Unit tests cover compatibility, enrollment, unknown/ambiguous decisions and persistence.

The existing research `results/dub/registry.json` remains a legacy development fixture. Registry v2 is now wired into the universal dubbing-script runtime through project-profile `scan` and human-approved `enroll` commands. Existing research outputs are not silently migrated.

### Project profiles

`supravoice/project.py` validates versioned JSON project configuration. `examples/project.template.json` shows source media, languages, audio-stream/channel policies, ASR, speaker embedding, segmentation, clustering, registry and output paths. Generic speaker and correction manifest templates live beside it. `scripts/supravoice_validate_project.py` validates a profile; `scripts/supravoice_dub_script.py scan --config project.json` can load it directly. Runtime adapter support is explicit: Parakeet, WhisperX alignment and precomputed word timestamps are currently wired in. Unknown future backends are rejected by the scan CLI.

### Audio ingestion

`supravoice/audio.py` loads libsndfile-supported sources, resamples to a declared sample rate, and returns provenance metadata. `supravoice/media.py` adds FFmpeg/ffprobe demux for audio/video containers. Multi-channel input now requires an explicit zero-based `--channel` selection or explicit `--downmix mean`; no hidden averaging is performed. Multi-audio-stream media requires explicit stream selection with `--audio-stream-index` or `media.audio_stream_index` in the project profile. The scan and word-turn diarization CLIs now accept explicit source/ASR inputs or a validated `project.json` profile, and save per-run manifests.

### Reusable model primitives

`supravoice/embeddings.py`, `supravoice/segmentation.py`, and `supravoice/clustering.py` isolate speaker embedding extraction, word-to-utterance segmentation, and cosine/two-stage clustering from dataset-specific benchmark scripts. The existing scripts preserve backward-compatible function aliases for historical experiment code.

Generic starter templates: `examples/speaker_catalog.template.json` and `examples/transcript_corrections.template.json`. The existing `reference/speaker_catalog.json` is a development fixture, not a global default.

### Generator integration

`scripts/supravoice_dub_script.py` now accepts optional `--corrections` and `--speaker-catalog` arguments. These settings are optional inputs; the code does not assume a particular game or character catalog.

## 3. Current dataset migration example

The 35 reviewed Scene 3 text corrections are stored at `reference/transcription_corrections/scene3.json`. This manifest demonstrates the generic correction format; it is not embedded as a hardcoded correction rule in the engine.

Apply it to an existing dialogue export:

```powershell
python scripts/supravoice_apply_text_corrections.py --input results/dub/scene3_dub_script.csv --corrections reference/transcription_corrections/scene3.json --output results/dub/scene3_dub_script_corrected.csv --scene-id scene3 --report results/dub/scene3_correction_report.json
```

One owner note differs slightly from the actual ASR text in the existing CSV (the line ending uses "ain't" rather than "isn't"). The manifest records the exact CSV source as `expected_text` and retains the owner's wording separately in `owner_note_original`; the replacement itself is tied to the stable line ID.

## 4. Validation

The transcript and speaker-catalog utilities use the Python standard library. Audio ingestion additionally requires NumPy, SciPy, and SoundFile. The current tests use synthetic dialogue, synthetic embeddings and generated tiny WAV fixtures; they do not require Mafia III source audio, downloaded ASR/embedding models, or a GPU.

```powershell
python -m unittest discover -s tests -v
```

GitHub Actions compiles the reusable package/CLI and runs these tests on the working branch and on pull requests.

Audio ingestion and normalization now require explicit sample-rate and channel policies. FFmpeg stream start times and configured manual offsets are preserved in the source timeline and applied to exported timestamps. Tests cover both direct WAV offsets and FFmpeg audio-stream start-time plus manual-offset composition. The remaining generalization work is to add richer media metadata (codec/bit depth), additional decoder/ASR adapters, and language-specific punctuation/tokenization profiles. Never assume channel 3 is the dialogue channel.

### Real local model smoke test — 2026-12-18

The project owner ran `scripts/supravoice_runtime_check.py` against local game audio and the actual ONNX models. The sanitized machine-readable result is stored at `results/runtime_validation/local_model_smoke_test_2026-12-18.json`.

- Media decoding and resampling: passed; mono audio at 48 kHz was converted to 16 kHz.
- Parakeet ASR: passed; Sherpa-ONNX 2.0.4 / Parakeet TDT 0.6B v2 INT8 returned 22 word records over the selected 24-second interval.
- Speaker embedding: passed; ERes2Net returned a finite 192-dimensional L2-normalized vector (norm 1.0) for a 2.08-second detected utterance.
- Python 3.14.6 and NumPy 2.4.6 were used on Windows 11.
- No runtime warnings or errors were reported.

This proves that the configured local media decoder, real Parakeet ASR inference, real ERes2Net model loading, and one embedding inference work together on the owner's machine. It does **not** establish transcript accuracy, accurate word boundaries, full-scene speaker diarization quality, calibrated identity matching, or GPU acceleration. Parakeet timing remains explicitly marked `approximate_token_end`.

## 5. Implementation status and next sequence

The first-scene manual speaker review and Registry v2 enrollment are complete for the current development dataset. Nine characters have reviewed enrollment records; the mixed speaker_11 group was correctly excluded. Do not repeat the review/enrollment step unless new audio evidence requires a correction.

The real local model smoke test also passed on 2026-12-18: Parakeet produced word records and ERes2Net produced a finite 192-dimensional embedding. This is an integration check, not an identity-quality benchmark.

### Current active milestone — ERes2Net cross-scene validation

The validation runner is scripts/supravoice_eres2net_cross_scene_validation.py. It reuses the existing manually reviewed scenes:

- Scene 1 supplies the reference gallery from manually reviewed single-speaker utterances.
- Scene 2 supplies seven owner-confirmed Donovan/Lincoln query crops from the existing listening review.
- Scene 3 supplies the manually reviewed full-scene reference labels, including known and open-set characters.

The experiment extracts embeddings without speaker labels, then uses the manual labels only for post-hoc evaluation. It reports pairwise similarity distributions, scene-1 gallery retrieval accuracy, open-set query scores, and an exploratory threshold sweep. It does not modify Registry v2 or set a production threshold. See docs/ERES2NET_CROSS_SCENE_VALIDATION.md for the run procedure.

### After the validation run

1. Inspect the held-out known-speaker retrieval results and open-set unknown scores. Decide whether ERes2Net is adequate for the current task or whether preprocessing/anchor quality needs further investigation.
2. Add a genuine forced-alignment adapter so approximate Parakeet token ends can be replaced by reliable word boundaries.
3. Expand unknown-rejection evaluation only when the existing annotations provide independent evidence; do not tune and report a threshold on the same held-out rows.
4. Integrate translation as a replaceable sentence-aware adapter, preserving the separate ASR-correction and identity stages.
5. Add TTS/voice cloning, timing-fit, and mixing as independent replaceable stages.
6. Add richer container/codec/bit-depth metadata and validate generalization on separate games before calling the system universal.

Claude's separate branch contains local-LLM translation and TTS experiments. Treat those as research inputs; do not merge the branch history wholesale. Reuse individual pieces only after reviewing their code, licenses, and local benchmark results.

## 6. Immediate next action

Run the ERes2Net validation in two stages from the repository root:

1. python scripts/supravoice_eres2net_cross_scene_validation.py --validate-only
2. python scripts/supravoice_eres2net_cross_scene_validation.py --threads 4

Use the existing Sherpa-ONNX environment and existing ERes2Net ONNX file. No new game scene, manual speaker re-review, enrollment, ASR run, or model download is needed for this experiment. Do not change project.json thresholds or the speaker Registry after the run.
