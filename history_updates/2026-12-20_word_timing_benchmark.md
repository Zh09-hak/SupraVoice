# 2026-12-20 — Independent word-timing benchmark scaffold

## L010 isolated recheck

The owner ran the one-utterance Scene 3 recheck with zero padding:
- Input: results/alignment/scene3_L010_review_input.json.
- Output: results/alignment/scene3_L010_alignment_recheck.json.
- Model: WAV2VEC2_ASR_BASE_960H, English, CPU.
- 1/1 utterance aligned; nine word records; zero errors.
- What: 36.611–36.732 s, diagnostic alignment score 0.264.
- The owner's earlier onset observation was approximately 36.70 s. The isolated result is about 89 ms earlier. It is diagnostic, not an independent reference boundary.

The prior 36.420–36.501 s interval remains rejected. Full-scene baseline and corrected JSON files remain unchanged.

## Benchmark sample prepared

A deterministic initial annotation sample was created from corrected Scene 3 alignment:
- 60 representative words, six per each of ten equal-duration source timeline bins.
- 30 challenge words, covering low-score cases, all unique owner-confirmed overlap words, short predicted intervals, and lexical stress cases.
- 90 unique candidates total, without replacement between partitions.
- Predicted word-level timestamps and scores are omitted from the annotation CSV to reduce anchoring bias.

Artifacts:
- reference/word_timing/scene3_word_timing_annotations.csv.
- reference/word_timing/scene3_word_timing_sampling_manifest.json.
- docs/WORD_TIMING_BENCHMARK.md.

## Reusable evaluator

Added supravoice/evaluation/word_timing.py, scripts/supravoice_prepare_word_timing_sample.py, and scripts/supravoice_evaluate_word_timing.py. The evaluator matches by (line_id, zero-based word_index), verifies token text, and reports start/end MAE, median/P90 absolute error, signed bias, within-50/100/200-ms boundary rates, duration MAE, coverage, and unmatched predictions. Representative and challenge partitions are reported separately.

Unit tests cover token normalization, boundary metrics, overlapping intervals, incomplete annotations, token mismatches, missing predictions, invalid reference intervals, and deterministic sample selection.

## Current status

The sample awaits independent manual annotation. No timing evaluation scores exist yet. Do not rerun WhisperX or regenerate this CSV once manual annotation begins. Scene 3 is an in-scene engineering diagnostic, not a held-out cross-game benchmark. The L019/L020 anonymous speaker-group discrepancy remains a separate diarization review.
