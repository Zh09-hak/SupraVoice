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

### Completed milestone — ERes2Net cross-scene validation (2026-12-20)

The experiment in scripts/supravoice_eres2net_cross_scene_validation.py has been run locally with the actual Sherpa-ONNX ERes2Net model. Results are committed under results/eres2net_cross_scene_validation/.

- 98/98 eligible embeddings extracted successfully; zero embedding failures.
- Scene 1 supplied 35 gallery anchors across eight characters. Scene 2 supplied seven owner-confirmed Donovan/Lincoln query anchors. Scene 3 supplied 56 reviewed query anchors.
- Held-out retrieval returned the correct Top-1 gallery character for 48/48 known-speaker queries. Those queries cover Donovan (12), Lincoln (35), and Senator Blake (1); this is not evidence for all gallery characters.
- Fifteen open-set queries (Cassandra 7, Vito 4, Thomas Burke 4) were evaluated without registering them.
- At an exploratory score threshold of 0.40, known-speaker recall was 100% and 14/15 open-set queries were rejected. At 0.50, 44/48 known queries were retained and all 15 open-set queries were rejected.
- The lowest known top score (0.442735) is below the highest unknown top score (0.460079). The score ranges overlap, so no single threshold separates all known and unknown queries.

This is promising retrieval evidence, not production calibration. Only three scenes are represented; utterance pairs are correlated; Scene 2 contains only seven owner-confirmed crops; and query coverage is imbalanced. Registry v2 remains unmodified, the production threshold remains null, and all decisions remain rank-only. See docs/ERES2NET_CROSS_SCENE_VALIDATION.md and results/eres2net_cross_scene_validation/report.md.

### Current active milestone — forced alignment

A live optional WhisperX adapter is now implemented in supravoice/adapters/whisperx.py and exposed through create_alignment_adapter(). The dedicated scripts/supravoice_force_align.py CLI accepts the existing dialogue CSV format (line_id, start, end, text), aligns supplied text against the source audio, and writes a WhisperX-style JSON that the existing WhisperXAlignmentLoader can consume.

The implementation is covered by mocked adapter and manifest tests and CI compile/CLI smoke checks. A real WhisperX local pilot was completed on 2026-12-20 using the English `WAV2VEC2_ASR_BASE_960H` alignment model on CPU.

Pilot artifact: `results/alignment/scene3_whisperx_alignment_pilot.json`.

- 10/10 utterance rows received word timestamps; 77 word records were returned.
- Status counts: 10 aligned, 0 partial, 0 unaligned, 0 errors.
- Diagnostic alignment-score mean/median: 0.7298 / 0.7680. Thirteen of 77 word scores were below 0.5; two were exactly 0.0. These scores are not calibrated probabilities or ground-truth accuracy.
- Important review flag: both `scene3_L009` and `scene3_L010` contain a timestamped “What” with score 0.0. The first is at 36.579–36.660 s, beyond L009's original end at 36.550 s; the second is at 36.420–36.501 s, before L010's original start at 36.550 s. This looks like a transcript/turn-boundary ambiguity or duplicated interjection and must be checked against the audio before full-scene alignment.
- Several other word intervals extend slightly outside their original utterance windows but remain within the CLI's 150 ms padded audio crops. In particular, inspect the L002/L003 boundary, where the final “me.” and the following “My” overlap in the aligned timeline.
- The output marks all ten rows as `aligned` because timestamped words were returned; this status alone does not mean every word boundary has been manually verified.

A full-source-text Scene 3 run was completed on 2026-12-20 and is stored at results/alignment/scene3_whisperx_alignment.json. It processed all 88 input rows and returned 701 word timestamps (88 aligned, 0 partial, 0 unaligned, 0 errors). The diagnostic score mean/median were 0.7513 / 0.8310; 100/701 words scored below 0.5 and five scored 0.0. These values are diagnostics, not calibrated confidence or timing accuracy.

The owner listened to and confirmed two transcript findings: L009's trailing “What” is extraneous and the single spoken “What” belongs to L010; L002 ends with “us”, not “me.” The already-approved correction manifest reference/transcription_corrections/scene3.json contains both corrections (along with the other reviewed Scene 3 text corrections). The owner also confirmed that L002's final word and L003's initial “My” genuinely overlap in the source audio. Preserve that cross-speaker overlap; do not shift or truncate timestamps to make the words sequential.

Important provenance detail: the committed full-scene JSON above was aligned against the original, uncorrected CSV. Keep it as a baseline artifact. The next run must first apply the reviewed correction manifest into a separate corrected CSV, then align that corrected CSV into a new JSON artifact. The original CSV and baseline JSON must remain unchanged.

The alignment CLI now distinguishes source-window overlap from aligned cross-utterance word overlap. The existing overlap_detected flag remains the flag for overlapping input row windows; word_overlap_detected and top-level word_overlap_regions report intersecting word intervals after alignment. These regions are candidates for listening review, not automatic proof or repair of simultaneous speech. The owner-confirmed boundary decisions and corrected-transcript rerun are described below in the immediate next action.

The adapter aligns supplied text; it does not transcribe, correct, translate, diarize, or assign speaker identities. It keeps unalignable words explicit and records alignment scores as diagnostics, not probabilities. Source-window overlaps and cross-utterance aligned-word overlaps are reported separately; neither is automatically repaired. No production timestamp replacement occurs automatically.

### After the full raw-transcript WhisperX run

1. Apply the existing approved Scene 3 correction manifest to a new CSV output. This preserves the raw export and incorporates the owner-confirmed L002 “us” and L009 duplicate-token removal.
2. Run full-scene forced alignment against that corrected CSV into a new JSON filename; preserve the current raw-transcript alignment JSON as a baseline.
3. Review the automatically reported cross-utterance word-overlap candidates. L002 “us” / L003 “My” is owner-confirmed genuine overlap and must remain overlapping; inspect other regions independently.
4. Review low/zero alignment-score words and sample boundaries against the waveform. Scores are diagnostics, not probabilities.
5. Add independent timing-quality evaluation against manually reviewed word boundaries; report boundary error and coverage, including unaligned words.
6. Integrate forced alignment as a replaceable timing stage after ASR/transcript correction, while preserving original ASR timing and transcript provenance.
7. Expand multilingual alignment only with language-appropriate acoustic models and separate evaluation per language.
8. Integrate translation as a replaceable sentence-aware adapter, then TTS/voice cloning, timing-fit, and mixing as independent stages.
9. Add richer container/codec/bit-depth metadata and validate generalization on separate games before calling the system universal.

Claude's separate branch contains local-LLM translation and TTS experiments. Treat those as research inputs; do not merge the branch history wholesale. Reuse individual pieces only after reviewing their code, licenses, and local benchmark results.

## 6. Immediate next action

The separate Python 3.13 WhisperX environment, 10-row pilot, and 88-row full run have already been completed. Do not recreate the environment or rerun the raw-text baseline.

First create a corrected transcript export using the existing, exact-ID-validated correction manifest:

~~~powershell
python scripts\supravoice_apply_text_corrections.py --input results\dub\scene3_dub_script.csv --corrections reference\transcription_corrections\scene3.json --output results\dub\scene3_dub_script_corrected.csv --scene-id scene3 --report results\dub\scene3_correction_report.json
~~~

Then run full alignment against the corrected export, preserving the original full-run JSON:

~~~powershell
python scripts\supravoice_force_align.py --audio samples\fmv_0391_channel03.wav --input results\dub\scene3_dub_script_corrected.csv --output results\alignment\scene3_whisperx_alignment_reviewed.json --language en --device cpu --threads 4
~~~

Review word_overlap_regions in the new output. The L002 “us” / L003 “My” intersection is confirmed by the owner as real speech overlap; preserve it. The L009 extra “What” must be absent from the corrected L009 text, while L010 retains its “What”. Review all other overlap candidates and low/zero-score words independently.

Keep results/dub/scene3_dub_script.csv, results/alignment/scene3_whisperx_alignment.json, the pilot JSON, and the new corrected artifacts as separate provenance stages. Do not make alignment output the production timing default until a manually reviewed timing sample and coverage report are available. No new scene selection, speaker re-review, enrollment, ASR rerun, or Registry v2 change is needed.
