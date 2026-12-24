# 2026-12-20 — WhisperX forced-alignment stage added

## Why

The Parakeet adapter currently returns word starts with estimated token ends marked approximate_token_end. A separate alignment step is required to attach reliable word-level timing to a transcript that has already been reviewed. Forced alignment must not be confused with ASR or transcript correction.

## Implementation

Added a live optional WhisperX alignment adapter:

- supravoice/adapters/whisperx.py — lazy optional import, mono 16 kHz validation, language-specific model loading, requested-window alignment, word timing normalization, explicit unaligned-word metadata, and alignment provenance.
- create_alignment_adapter() in supravoice/adapters/factory.py.
- WhisperXForcedAlignmentAdapter is exported from supravoice/adapters/__init__.py.
- scripts/supravoice_force_align.py — reads the existing dub-script CSV shape or JSON utterance manifests, aligns each row independently, preserves line IDs, flags overlapping windows, and writes a WhisperX-loader-compatible JSON.
- pyproject.toml — optional alignment dependency; Python 3.14 is intentionally excluded by WhisperX's current package compatibility.
- tests/test_whisperx_alignment.py and tests/test_force_align_cli.py — mocked model-output conversion, validation, caching, manifest parsing, and overlap-flag coverage.
- docs/WHISPERX_FORCED_ALIGNMENT.md — dedicated environment and local pilot instructions.
- docs/UNIVERSAL_ARCHITECTURE.md, NEXT_PHASE_PLAN.md, and this history log updated.

The implementation does not change Parakeet ASR, ERes2Net extraction, diarization, the speaker catalog, or Registry v2. The forced-alignment adapter receives transcript text as input and does not modify it. Alignment scores are diagnostics, not probabilities.

## Runtime compatibility

WhisperX 3.8.x requires Python <3.14. The local project smoke-test environment uses Python 3.14.6, so alignment is intentionally isolated in a separate Python 3.13 (or 3.12) environment. CPU is the documented first-run device; no AMD GPU acceleration is claimed.

## Validation status

The adapter and CLI are covered by synthetic/mocked tests and GitHub Actions compile/help checks. CI does not install WhisperX or download acoustic weights. A real WhisperX model run has **not** yet been performed in the owner's environment. The next action is the ten-row Scene 3 pilot described in docs/WHISPERX_FORCED_ALIGNMENT.md, followed by local listening review before full-scene alignment.


## Source timeline offset handling

A final review identified that source CSV intervals can be expressed on the original media timeline while the decoded waveform is zero-based. The CLI now subtracts audio_metadata.timeline_offset_seconds before slicing each utterance and adds the offset back to aligned word and window timestamps. Unit tests cover positive and negative offsets and reject non-finite offsets. This keeps alignment compatible with the timeline mapping already used by the dub-script exporter.


## Real WhisperX pilot run — 2026-12-20

The owner ran the real WhisperX alignment model locally and committed the 10-row Scene 3 pilot at `results/alignment/scene3_whisperx_alignment_pilot.json`.

- Model: `WAV2VEC2_ASR_BASE_960H`, English, CPU, 16 kHz.
- Input: first 10 rows of `results/dub/scene3_dub_script.csv`, using the existing Scene 3 source WAV.
- 10/10 rows received timestamped word records; 77 word records total.
- Summary: aligned 10, partial 0, unaligned 0, errors 0.
- Diagnostic score mean: 0.7298; median: 0.7680; 13/77 scores below 0.5; two scores equal to 0.0. These scores are not calibrated probabilities.

### Manual-review flags

- L009 and L010 both contain a “What” token with a 0.0 score. L009's token is at 36.579–36.660 s, past its source end (36.550 s); L010's token is at 36.420–36.501 s, before its source start (36.550 s). Verify the actual audio and decide whether the transcript/turn segmentation duplicates an interjection.
- L002's “me.” extends to 22.230 s while L002 ends at 22.080 s; L003's “My” begins at 22.191 s while L003 begins at 22.240 s. These words overlap in the aligned timeline; check the source before correcting either timestamp.
- Eleven timestamps fall outside their corresponding original line windows, although they remain within the CLI's padded crop windows. Other diagnostic scores below 0.5 should also be listened to.

A row's `aligned` status means the aligner returned timestamped word records and no words were explicitly unaligned. It is not a manual quality verdict. The pilot does not yet justify a full-scene production alignment or a production timing replacement. Next step: resolve the flagged words/turn boundaries by listening, then run the full Scene 3 manifest and evaluate a manually checked subset.


## Owner-confirmed transcript review and full-scene raw alignment — 2026-12-20

The owner manually checked the two flagged audio locations:

- L009's trailing “What” is extraneous. The single spoken “What” belongs to L010 and remains there.
- L002's final word is “us”, not “me”. The owner confirmed that this final word genuinely overlaps with L003's opening “My” in the source audio. Preserve the overlap; do not shift, clip, or force the two words into a sequential timeline.

Both text corrections were already present in the approved reference/transcription_corrections/scene3.json manifest. The raw source CSV is intentionally retained unchanged. The committed full-scene artifact results/alignment/scene3_whisperx_alignment.json was aligned against that raw CSV, so it is a baseline rather than the corrected-transcript alignment.

### Full raw-transcript run

- 88/88 utterance rows returned timestamped words; 701 word records total.
- Status: 88 aligned, 0 partial, 0 unaligned, 0 errors.
- Diagnostic alignment-score mean/median: 0.7513 / 0.8310; 100/701 words below 0.5 and five exactly 0.0. Scores are not calibrated probabilities or timing-accuracy measurements.
- Fifty word intervals extend beyond their own source row boundaries. Some are cross-utterance overlaps; inspect rather than clipping them.
- A cross-line timestamp analysis found six overlapping word pairs in this raw result. Only L002/L003 has been confirmed by the owner as true overlapping speech; the other candidates still require review. The L009/L010 duplicate “What” is a transcript artifact and should disappear when the approved corrections are applied.

### Overlap reporting improvement

The original overlap_detected field only represents overlap between input utterance windows; it does not inspect aligned word intervals. It therefore remained false for L002/L003 because the source CSV row windows do not overlap, despite the owner-confirmed word-level overlap. The CLI now adds per-row word_overlap_detected and top-level word_overlap_regions for cross-utterance word-timestamp intersections. These are review candidates and do not change any timestamps.

### Next local run

Apply the existing correction manifest to create results/dub/scene3_dub_script_corrected.csv, then run full alignment into results/alignment/scene3_whisperx_alignment_reviewed.json. Keep the original CSV and raw alignment JSON unchanged. Review all newly reported overlap candidates, preserving the confirmed L002 “us” / L003 “My” overlap.


## Manual review of corrected Scene 3 alignment overlaps — 2026-12-20

The owner listened to all six cross-utterance word-overlap candidates in `results/alignment/scene3_whisperx_alignment_reviewed.json` and supplied the following decisions:

- L002 `us.` / L003 `My`: confirmed genuine overlap (39 ms).
- L009 `Burke.` / L010 `What`: no overlap. The single `What` starts at approximately 36.70 s. WhisperX placed it at 36.420–36.501 s with score 0; that timestamp is rejected. Only an approximate onset is known, not an exact end.
- L018 `two.` / L019 `Then,`: confirmed genuine overlap (98 ms).
- L019 `then.` / L020 `It's`: no overlap; the owner hears one person speaking.
- L035 `traffic.` / L036 `And`: confirmed brief genuine overlap (81 ms).
- L035 `traffic.` / L036 `what`: confirmed brief genuine overlap (58 ms). These two pairwise intersections are one short L035/L036 overlap passage.

This yields four confirmed pairwise overlapping word intervals (three utterance-pair passages) and two confirmed non-overlap candidates. All decisions and the approximate L010 timing note are recorded in `results/alignment/scene3_word_overlap_review.json`. The review file references both source artifact blob SHAs and is separate from the WhisperX JSON: no model-generated timestamps or source transcripts were overwritten.

A consistency note was also recorded: L019 and L020 currently have different anonymous speaker-group labels (`speaker_3` and `speaker_2`), although the owner reports one person speaking in that passage. This requires separate diarization/segmentation review; no speaker identities were changed.

### Current next actions

1. Re-align only L010 in isolation with zero padding to investigate the `What` boundary, then listen again. The owner's 36.70 s observation is approximate and must not be treated as a complete gold word interval.
2. Resolve the L019/L020 speaker-group discrepancy in a separate diarization review.
3. Start a manually annotated timing reference set and measure word-boundary error and coverage independently of alignment scores.
