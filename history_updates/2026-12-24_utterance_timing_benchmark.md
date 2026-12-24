# 2026-12-24 — Correct benchmark unit to utterance boundaries

## Owner clarification

The project owner clarified that the 90-row manual sheet contains manually recorded **utterance start/end intervals**, not per-word phonetic boundaries. The owner also explained that reliably hand-timing each word from listening alone is not practical and that the manual reference may contain a few milliseconds of human uncertainty.

This corrects the earlier benchmark instruction. The prior word-level evaluator must not be run against these utterance intervals.

## Migration

- Preserved the original `reference/word_timing/scene3_word_timing_annotations.csv` without edits.
- Collapsed 90 word-sample rows to 49 unique line IDs in `reference/utterance_timing/scene3_utterance_timing_annotations.csv`.
- Retained original row IDs, source transcript/window metadata, and exact manual timestamp strings.
- Converted the owner's `reviewer=verified` marker into `reference_status=verified` in the new utterance sheet, because the owner confirmed that the default `pending` status had been left unchanged by mistake.
- Kept `scene3_L088` ambiguous because its recorded end value is the non-numeric string `280-350`; no decimal was guessed.

## New evaluation

Added:
- `supravoice/evaluation/utterance_timing.py`
- `scripts/supravoice_prepare_utterance_timing_sample.py`
- `scripts/supravoice_evaluate_utterance_timing.py`
- `tests/test_utterance_timing_evaluation.py`
- `docs/UTTERANCE_TIMING_BENCHMARK.md`

The evaluator scores two distinct interval sources for each line: the original input/source window and the first-to-last aligned-word envelope. It reports separate start/end errors, tolerance rates, duration MAE, coverage, and selection-origin strata.

No individual word boundary is treated as manually verified. The word-level benchmark remains unscored.
