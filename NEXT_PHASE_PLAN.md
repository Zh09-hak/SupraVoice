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

### Completed milestone — forced alignment and manual overlap review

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

### Completed milestone — full Scene 3 corrected-transcript alignment and manual overlap review (2026-12-20)

The owner applied the approved 35-row correction manifest and aligned all 88 corrected transcript rows. Artifacts:

- Corrected transcript: `results/dub/scene3_dub_script_corrected.csv`.
- Correction report: `results/dub/scene3_correction_report.json` (35 applied, 0 rejected, 0 issues).
- Corrected-text alignment: `results/alignment/scene3_whisperx_alignment_reviewed.json`.
- Manual overlap review: `results/alignment/scene3_word_overlap_review.json`.

The corrected alignment returned 716 word records: 88 aligned, 0 partial, 0 unaligned, 0 errors. Diagnostic alignment-score mean/median were 0.7328 / 0.8285; 125/716 scores were below 0.5 and six were exactly 0. These scores are not calibrated probabilities or timing-error estimates.

The owner listened to all six cross-utterance word-overlap candidates and recorded:

- Confirmed real overlap: L002 `us.` / L003 `My` (39 ms), L018 `two.` / L019 `Then,` (98 ms), and L035 `traffic.` overlapping L036 `And` (81 ms) and `what` (58 ms). Preserve these four pairwise intervals; the two L035/L036 pairs represent one short overlap passage.
- Confirmed no overlap: L009 `Burke.` / L010 `What`; and L019 `then.` / L020 `It's`. Do not classify these model timestamp intersections as simultaneous speech.
- L010's single `What` begins at approximately 36.70 s according to the owner. WhisperX's output at 36.420–36.501 s (score 0) is rejected for timing use. Only an approximate start observation is available; no manually reviewed end boundary has been supplied.

One separate metadata note: L019 and L020 currently have different source speaker-group labels (`speaker_3` and `speaker_2`), while the owner reports one person speaking through this passage. This is a potential diarization/segmentation consistency issue, not a reason to mark a word overlap or automatically reassign speakers.

The overlap review is stored separately from WhisperX output. It does not rewrite alignment timestamps or source CSVs. See `results/alignment/scene3_word_overlap_review.json` for the pair-level decisions and provenance.

Claude's separate branch contains local-LLM translation and TTS experiments. Treat those as research inputs; do not merge the branch history wholesale. Reuse individual pieces only after reviewing their code, licenses, and local benchmark results.

### Completed milestone — utterance timing reference corrected and evaluation refreshed (2026-12-24)

The owner corrected the source entries WT089 and WT090 for `scene3_L088`: the utterance end is `280.350` seconds. The deduplicated reference and evaluation report were regenerated from the current source annotation CSV.

- Original 90-row word-sample sheet remains preserved.
- Deduplicated utterance reference: 49/49 verified, one row per unique line.
- L088 is now included; no ambiguous or pending rows remain.
- Updated report: `results/utterance_timing_benchmark/scene3_utterance_timing_evaluation.json`.

The seven-line crop-padding diagnostic was completed on 2026-12-24 and is stored at `results/alignment/scene3_outlier_padding_2s.json` (7 aligned, 0 errors). Two-second padding recovered the leading words in L029 and L041 near their verified manual starts, but the wide crops pulled neighboring speech into L018, L020, and L084; L080 did not materially improve. Do not increase the global/default padding or copy the 2-second diagnostic timestamps into production.

The follow-up manual-window recheck was completed on 2026-12-27 and is stored at `results/alignment/scene3_manual_window_150ms.json`. Using the verified manual utterance intervals as crop windows and standard 0.15 s padding yielded 2 aligned, 0 partial, 0 unaligned, 0 errors, and 0 cross-utterance word-overlap regions. L029 `Now` began at 94.961 s against a 94.950 s reference (+11 ms); L041 `So,` began at 140.741 s against 140.750 s (-9 ms). Their aligned-word envelope ends were 231 ms and 152 ms earlier than the manual ends. L029 `we're` retains a very low diagnostic alignment score (0.042), which should remain a focused word-level review flag. This confirms that the large onset outliers were caused by stale input crop windows after the leading text was corrected. Because the crop windows were anchored to manual intervals, this is a controlled crop/alignment diagnostic, not an independent boundary-prediction benchmark. Preserve the full-scene alignment and all original annotations.

The next cross-scene pilot is prepared in `docs/FMV_0200_UTTERANCE_TIMING_PILOT.md`: 15 utterances from `fmv_0200_channel03_full.wav`, with input windows from ASR/VAD source segments and a separate blank manual timing reference. The old `fmv_0200_channel03_reference_candidates.csv` contains WhisperX-derived candidate times and is not independent timing ground truth. Run the 15-line alignment and manually annotate only utterance-level start/end boundaries; do not run another full-scene alignment.

The current Scene 3 benchmark evaluates utterance spans, not individual word boundaries. It is not a word-level accuracy certificate and does not justify replacing all production timestamps automatically.

### Separate speaker-group follow-up

The owner reports L019 and L020 are spoken by one person, but the corrected transcript retains anonymous labels speaker_3 and speaker_2. Keep this as a separate diarization/segmentation consistency review. Do not change canonical speaker identities or Registry enrollment as part of timing annotation.

No additional ASR run, speaker enrollment, Registry v2 threshold change, or full-scene alignment rerun is needed.

### Added milestone — non-destructive alignment quality control (2026-12-31)

A standalone QC pass now inspects existing WhisperX-style alignment JSON without loading a speech model or modifying alignment artifacts.

- Core logic: supravoice/alignment_qc.py.
- CLI: scripts/supravoice_alignment_qc.py.
- Tests: tests/test_alignment_qc.py.
- User instructions: docs/ALIGNMENT_QUALITY_CONTROL.md.

Default diagnostic heuristics:
- Flag a first/last aligned word within 0.10 seconds of the recorded audio crop boundary.
- Report individual alignment scores below 0.50.
- Report missing/invalid alignment windows, malformed word intervals, unaligned tokens, and existing cross-utterance overlap flags.

These values are review heuristics only. Alignment scores are not calibrated probabilities; technical status "aligned" is not proof of correct placement. QC writes separate JSON and Markdown reports and never changes source timestamps, transcript rows, or production artifacts.

Next owner action: run the core unit tests, generate QC reports for the fmv_0200 15-utterance pilot and corrected Scene 3 alignment, then inspect crop-edge and low-score findings. Keep all original alignment JSON files unchanged. Do not promote diagnostic warnings to automatic timestamp edits or production acceptance rules.

### Completed checkpoint — QC reports for Scene 3 and fmv_0200 (2026-12-31)

Both QC artifacts are now present:
- Scene 3: `results/alignment/scene3_whisperx_alignment_reviewed_qc.json` and `.md`.
- fmv_0200: `results/alignment/fmv_0200_timing_pilot_qc.json` and `.md`.

The fmv_0200 QC report was generated from the already-committed `fmv_0200_timing_pilot_150ms.json`; no WhisperX inference was rerun and the source alignment JSON was not modified. Its source blob SHA at report generation was `d75fa7609629b09308fb2b323d78a1ba735f52c6`.

fmv_0200 summary (15 utterances / 207 word records):
- 15/15 technical status aligned; 0 partial, 0 unaligned, 0 errors.
- 34/207 word scores below the diagnostic 0.50 threshold.
- One crop-start warning: GT029. Its first timestamp (114.2899 s) is 0.1 ms before the rounded recorded crop start (114.2900 s), and its low-scoring words include "They" 0.124 and "all" 0.088.
- No crop-end warnings and no cross-utterance word-overlap flags.
- 11/15 utterances have at least one QC warning; 35 warnings total.

GT029's separate verified manual-window diagnostic remains decisive for this specific case: with the manually verified crop, the phrase aligned at 115.421–116.229 s against the 115.450–116.200 s reference. Preserve both diagnostic artifacts; do not rewrite the original 15-line pilot timestamps.

Scene 3 QC summary (88 utterances / 716 word records):
- 88/88 technical status aligned.
- 125/716 word scores below 0.50.
- 15 crop-start warnings, 16 crop-end warnings, and 9 records carrying a cross-utterance overlap flag.
- 64/88 utterances with at least one warning; 165 warnings total.

Interpretation cautions:
- QC thresholds are triage heuristics, not calibrated accuracy criteria.
- Scene 3 overlap flags are candidates; compare them with the existing owner-reviewed `scene3_word_overlap_review.json` before creating any new review task. Do not ask the owner to repeat already-completed overlap listening.
- Known Scene 3 cases such as the rejected L010 "What" timestamp and the L029/L041 manual-window rechecks must retain their existing evidence and dispositions.

Next step: produce a deduplicated, evidence-aware manual review queue prioritizing unresolved crop-edge cases and representative low-score words. Carry forward existing owner verdicts as resolved context; do not rerun full-scene alignment, increase global padding, or auto-edit production timestamps.

### QC refinement — low-scoring boundary words near crop edges (2026-12-31)

A second, combined review signal was added after comparing the two manually timed scene samples. The existing hard crop-edge warning remains at 0.10 s. A new experimental warning is emitted when the first/last aligned word is within 0.15 s of the crop edge AND that boundary word's score is below 0.50:

- `LOW_SCORE_NEAR_CROP_START`
- `LOW_SCORE_NEAR_CROP_END`

The individual word-score warnings remain unchanged. This combined warning is a triage cue only; it does not trigger realignment or reject an utterance.

Exploratory comparison on 64 verified utterances (49 Scene 3 + 15 fmv_0200):
- 18 utterances had at least one aligned-word-envelope boundary error above 200 ms; four were above 500 ms.
- The combined 0.15 s + boundary-score-below-0.50 rule flagged 17 utterances; 11/17 also had a boundary error above 200 ms, and all four above-500-ms cases were flagged.
- This is a small, project-specific sample, not an independent calibration set. At least one flagged case (fmv_0200 GT035) had good utterance boundaries, so false positives remain expected.
- Simply widening the general crop-edge threshold from 0.10 to 0.15 s would produce more warnings (30/64 in this sample) and is not adopted.

The most useful contrast is GT029:
- Original fmv_0200 crop: first word was at the crop boundary with low score; QC now reports both `CROP_EDGE_START` and `LOW_SCORE_NEAR_CROP_START`.
- Verified manual-window recheck: no crop-edge or combined boundary warning; only the interior word "the" remains low-scoring.
- Scene 3 L029 is now caught by the combined warning at a 140.9 ms start margin even though it falls outside the original 100 ms hard-edge threshold.
- Scene 3 L041 is also caught (first word "So," score 0.0 at 61 ms from crop start).

Updated QC reports:
- `results/alignment/fmv_0200_timing_pilot_qc.json/.md`
- `results/alignment/scene3_whisperx_alignment_reviewed_qc.json/.md`
- `results/alignment/fmv_0200_gt029_manual_window_150ms_qc.json/.md`

Next step: build a selective retry *diagnostic* for a handful of unresolved combined-warning cases. It should compare original vs expanded-context alignments, detect neighbor-window/word conflicts, and keep both outputs. It must not overwrite production timestamps or blindly increase global padding. Existing owner-reviewed overlap decisions and known Scene 3/GT029 manual-window rechecks must be carried forward as resolved evidence.

### Prepared checkpoint — QC-selected Scene 3 manual-window recheck (2026-12-31)

A four-line diagnostic is prepared in:
- Input: `reference/utterance_timing/scene3_qc_manual_window_recheck_input.csv`.
- Instructions: `docs/SCENE3_QC_MANUAL_WINDOW_RECHECK.md`.

Selected lines:
- L005: final word score 0.187 at crop end; full-scene end is about 240 ms early.
- L018: final word score 0.142 at crop end; full-scene end is about 550 ms early. Preserve the owner-confirmed real overlap with L019.
- L020: both crop edges are near; full-scene start/end are about 239/341 ms early. Preserve the owner-confirmed no-overlap verdict with L019.
- L037: last word is effectively at the crop end (0.1 ms margin), but its score is 0.536; tests edge-only behavior.

Use verified manual utterance windows with standard 0.15 s padding. This is diagnostic only, not a new independent benchmark or a production update. L029/L041 and fmv_0200 GT029 are excluded because their manual-window diagnostics already exist.

Completed owner action — four-line manual-window recheck (2026-12-31)

The owner ran and committed `results/alignment/scene3_qc_manual_window_recheck_150ms.json` in commit [`6a5a7ab`](https://github.com/Zh09-hak/SupraVoice/commit/6a5a7abecc4c50876297a5ab11ca540968405ad0). All four rows aligned (40 word records, zero unaligned words/errors). L037 now matches its verified utterance boundaries within 11 ms. L005's end improved by 350 ms but its first word remains at the crop start with score 0.000; L018's end improved by 337 ms but remains 213 ms early; L020 improved only modestly and its first word remains at the crop start with score 0.343. Preserve the confirmed L018/L019 overlap and L019/L020 no-overlap decisions. No production timestamps or references were changed. Full comparison: `docs/SCENE3_QC_MANUAL_WINDOW_RECHECK_RESULTS.md`.

Completed owner action — isolated L005 left-context recheck (2026-12-31)

The owner committed `results/alignment/scene3_l005_left_context_recheck_300ms.json` in commit [`d2ab57c`](https://github.com/Zh09-hak/SupraVoice/commit/d2ab57c86d9a0da22cf3594a79086ccf6a1b2230). The same BASE alignment model was run with a crop beginning at 26.250 s (300 ms before the verified 26.550 s utterance start). L005 remained fully aligned (11 words, 0 unaligned, 0 errors). The first token `It's` moved 161 ms inside the crop, but its score remained 0.000 and its start remained 139 ms earlier than the verified utterance boundary. Thus crop-edge pinning alone does not explain the low score. The final word-envelope end improved to 52 ms early versus 240 ms early in the original full-scene result; the final token score is 0.145. See `docs/SCENE3_L005_LEFT_CONTEXT_RECHECK_RESULTS.md`.

Completed owner action — L005 alternate aligner comparison (2026-12-31)

The owner committed `results/alignment/scene3_l005_alternate_aligner_large_lv60k.json` in merge commit [`506bb07`](https://github.com/Zh09-hak/SupraVoice/commit/506bb07dd781a94bae383602b80da9cd58173e8f). The LARGE_LV60K model returned 11 aligned words, zero unaligned words and zero errors. It placed the supplied first token `It's` at 26.290–26.431 s (score 0.292), with a word-envelope interval of 26.290–28.830 s.

Owner listening update: the owner cannot clearly hear `It's` in L005, but it may be present very quietly. Its status is unresolved, not confirmed absent or confirmed present. The wording originated from subtitle-derived text; preserve that provenance. Forced alignment cannot independently verify lexical presence, so neither the BASE nor LARGE model's timestamp/score settles audibility. Keep all historical diagnostics unchanged and do not promote this output to production. Full result and updated interpretation: `docs/SCENE3_L005_ALTERNATE_ALIGNER_RECHECK_RESULTS.md`.

Next project action: continue with the prepared selective manual-window diagnostic for other unresolved QC cases (see the checkpoint below). Keep L005 `It's` unresolved and potentially very quiet; no further L005 alignment or transcript edit is requested now. Retain its subtitle-derived provenance and all historical artifacts. Do not alter the manual whole-utterance timing reference, original full-scene alignment, or production timestamps.


### Completed checkpoint — selective Scene 3 QC manual-window recheck (2026-12-31)

The owner ran and committed `results/alignment/scene3_qc_selective_retry_manual_windows_150ms.json` in commit [`2452a2a`](https://github.com/Zh09-hak/SupraVoice/commit/2452a2adb74b523a59001854201723c0fbe09037).

- Input: `reference/utterance_timing/scene3_qc_selective_retry_manual_window_input.csv`.
- Model: `WAV2VEC2_ASR_BASE_960H`, CPU, standard 0.15 s padding.
- 5/5 aligned, 0 partial, 0 unaligned, 0 errors; four cross-utterance word-overlap candidates.
- GitHub Actions `Python core tests` passed (run `52952956015`).

Envelope-boundary errors against the verified **whole-utterance** intervals (start/end):
- L010: −230/−222 ms baseline → −150/−232 ms. The first token `What` remains pinned to the crop start at 36.500 s with score 0.000. Owner's approximate word-onset observation (~36.70 s) remains separate from the utterance boundary.
- L018: −48/−550 ms → −49/−213 ms, matching its previous controlled manual-window output. It is included as the unchanged comparison row for L019.
- L019: −248/−20 ms → −150/−11 ms. The first token `Then,` remains at crop start (63.350 s), score 0.468.
- L046: +240/−191 ms → −10/−191 ms. The stale onset window is corrected by the manual crop; `Hold` score remains 0.314.
- L052: −22/−240 ms → −29/−173 ms. The final `thing` score remains low (0.244) but the word is about 323 ms from the crop end, so this is not a simple crop-edge case.

The run reports four L018/L019 word-intersection candidates (35, 145, 65 and 15 ms). Keep them as unreviewed model candidates only. The owner-confirmed real L018/L019 speech overlap remains authoritative; do not replace the existing overlap review or infer that the exact model word pairs are correct. Preserve the separate owner-confirmed L019/L020 no-overlap decision.

Full comparison and decisions: `docs/SCENE3_QC_SELECTIVE_RETRY_RESULTS.md`. The output is diagnostic only. No transcript, speaker assignment, reference, overlap verdict, or production timestamp was changed.

### Completed checkpoint — isolated L010/L019 left-context recheck (2026-12-31)

The owner ran and committed `results/alignment/scene3_l010_l019_left_context_recheck_300ms.json` in commit [`977a78d`](https://github.com/Zh09-hak/SupraVoice/commit/977a78db2cec6788bccdef1c5038656ac010ba86).

- Input: `reference/utterance_timing/scene3_l010_l019_left_context_recheck_input.csv`.
- Model: `WAV2VEC2_ASR_BASE_960H`, CPU, standard 0.15 s padding.
- 3/3 aligned, 0 partial, 0 unaligned, 0 errors; 3 word-intersection candidates.
- GitHub Actions `Python core tests` passed (run [`52954357118`](https://github.com/Zh09-hak/SupraVoice/actions/runs/52954357118)).
- Full interpretation: `docs/SCENE3_L010_L019_LEFT_CONTEXT_RECHECK_RESULTS.md`.

Results against verified **whole-utterance** intervals (word-envelope errors, start/end):
- L010: reference 36.650–38.300 s; new envelope 36.390–38.127 s (−260/−173 ms). The first token `What` moved from 36.500 s to 36.390 s after the crop start moved from 36.500 s to 36.350 s. It is now 40 ms inside the crop, score 0.214, but its true word onset remains unresolved. The owner's approximate ~36.70 s word-onset observation is separate from the whole-utterance reference.
- L018: unchanged from the prior paired run; envelope 61.251–63.687 s against 61.300–63.900 s (−49/−213 ms). This remains the overlap-context control.
- L019: reference 63.500–64.550 s; new envelope 63.200–64.538 s (−300/−12 ms). `Then,` moved exactly with the expanded crop start (63.350 → 63.200 s) and remains at the new crop boundary; score changed 0.468 → 0.342. This is strong evidence of continued crop-edge sensitivity in this test, not proof of the true word onset or lexical presence.

The run reports three unreviewed L018/L019 word-intersection candidates: L018 `trust` / L019 `Then,` (185 ms); L018 `these` / L019 `get` (122 ms); and L018 `two.` / L019 `the` (1 ms). Preserve the owner's confirmed real speech overlap between L018/L019, but do not treat the exact word-pair candidates as confirmed. Preserve the separate owner-confirmed L019/L020 no-overlap decision.

The output is diagnostic only. Do not increase global padding or promote timestamps to production. No transcript, speaker assignment, reference, overlap verdict, or production timestamp was changed.

### Completed checkpoint — isolated L010/L019 alternate-model comparison (2026-12-31)

The owner ran and committed `results/alignment/scene3_l010_l019_alternate_aligner_large_lv60k.json` in commit [`979c7cb`](https://github.com/Zh09-hak/SupraVoice/commit/979c7cb2c6d35be4123eebe0063c84a6344ed5c5).

- Input: `reference/utterance_timing/scene3_l010_l019_left_context_recheck_input.csv`.
- Model: `WAV2VEC2_ASR_LARGE_LV60K_960H`, CPU, same three audio crops and 0.15 s padding as the BASE comparison.
- 3/3 aligned, 0 partial, 0 unaligned, 0 errors; two word-intersection candidates.
- GitHub Actions `Python core tests` passed (run [`52960036457`](https://github.com/Zh09-hak/SupraVoice/actions/runs/52960036457)).
- Full comparison: `docs/SCENE3_L010_L019_ALTERNATE_ALIGNER_RECHECK_RESULTS.md`.

Findings:
- L010 `What`: BASE 36.390–36.592 s (40 ms inside crop), LARGE 36.592–36.713 s (242 ms inside crop). LARGE moves the first token 202 ms later. The LARGE whole word-envelope start is 58 ms before the verified utterance start, compared with 260 ms early for BASE. This is a meaningful change, not proof of exact word onset. The next token `the` has a much lower LARGE score (0.286 vs BASE 0.902), so the change is not a uniform improvement.
- L019 `Then,`: BASE 63.200–63.403 s at the crop boundary; LARGE 63.220–63.382 s, only 20 ms inside. The full envelope start moves 20 ms later; the end is unchanged. The onset remains unresolved.
- L018: the envelope end moves from 63.687 s (BASE) to 63.506 s (LARGE), 181 ms earlier. Several late-word positions shift materially between checkpoints; with only whole-utterance reference boundaries, neither model's word placements can be called correct.
- The exact L018/L019 word-pair overlap candidates differ between models. Preserve the owner-confirmed real speech overlap between these utterances and the separate L019/L020 no-overlap verdict; do not promote individual word-pair candidates.

Decision: retain both diagnostics, keep BASE as the current default, and do not change production timestamps or global padding. The three-row model comparison is not enough to justify switching the alignment model. No transcript, speaker assignment, reference, overlap verdict, or production timestamp was changed.

### Completed checkpoint — five-row identical-window BASE/LARGE comparison (2026-12-31)

The owner ran and committed `results/alignment/scene3_qc_selective_retry_manual_windows_large_lv60k.json` in commit [`5606fd0`](https://github.com/Zh09-hak/SupraVoice/commit/5606fd0e6efaf11f144f7a71ebcfaef126b6a911).

- Input: `reference/utterance_timing/scene3_qc_selective_retry_manual_window_input.csv`.
- BASE output: `results/alignment/scene3_qc_selective_retry_manual_windows_150ms.json`.
- LARGE model: `WAV2VEC2_ASR_LARGE_LV60K_960H`, CPU, 4 threads, 0.15 s padding.
- 5/5 aligned, 0 partial, 0 unaligned, 0 errors; one word-intersection candidate in the LARGE result.
- Full comparison: `docs/SCENE3_QC_SELECTIVE_RETRY_ALTERNATE_ALIGNER_RESULTS.md`.

Word-envelope errors against verified **whole-utterance** intervals (start/end):
- L010: BASE −150/−232 ms → LARGE −49/−192 ms. `What` moved from the crop start to 101 ms inside the crop; score 0.000 → 0.360. The next token `the` is lower (0.763 → 0.500), and `me?` is 0.100.
- L018: BASE −49/−213 ms → LARGE −49/−394 ms. The ending moved 181 ms earlier; the final words shift by 181–363 ms. No word-level reference exists to decide which model is right.
- L019: BASE −150/−11 ms → LARGE −110/−11 ms. `Then,` is only 40 ms inside the crop and its score falls 0.468 → 0.383; `the` is 0.086.
- L046: BASE −10/−191 ms → LARGE −30/−171 ms. `Hold` score increases 0.314 → 0.442, but remains below the diagnostic 0.50 threshold. Boundary changes are small and mixed.
- L052: BASE −29/−173 ms → LARGE −9/−153 ms. `thing` score increases 0.244 → 0.535 without moving its start; it ends 20 ms later and remains about 303 ms before the crop end.

The number of words below the diagnostic score threshold 0.50 is 9/41 for BASE and 10/41 for LARGE. BASE reported four L018/L019 word-intersection candidates; LARGE reported one different candidate. The confirmed real overlap between the utterances is preserved, but the exact model word pairs remain unreviewed.

Decision: retain the LARGE output as a diagnostic, keep BASE as current default, and do not change global padding or production timestamps. The five-row comparison does not justify selecting a model based on score totals or technical aligned status.

### Prepared checkpoint — blinded word-level microbenchmark (2026-12-31)

The next step is to create a small independent word-level reference, because current manual annotations provide verified **whole-utterance** boundaries only. The model comparisons cannot establish exact word placement without word-level ground truth.

Prepared files:
- Template: `reference/utterance_timing/scene3_word_level_microbenchmark.csv`.
- Instructions: `docs/SCENE3_WORD_LEVEL_MICROBENCHMARK.md`.
- Audio: `samples/fmv_0391_channel03.wav`.

The template selects eight disputed words: L010 `What`; L018 `trust`, `these`, `two`; L019 `Then,` and `the`; L046 `Hold`; L052 `thing`. Annotate their audible word start/end times independently in the original audio timeline. Mark lexical presence separately as heard, uncertain, or not audible. Do not inspect BASE/LARGE timestamps while annotating, do not infer words from subtitles, and allow L018/L019 word intervals to overlap. If a word is uncertain or not audible, leave its boundary fields blank.

After annotation, commit only the completed CSV. Compare BASE and LARGE against this small independent word-level reference. Do not generalize the result to all Scene 3 dialogue or modify any production timing or prior artifacts.
