# Independent utterance-timing benchmark

## Purpose and scope

The first manual timing pass was intended to capture **whole utterance start/end times**, not individual word boundaries. The owner confirmed that manually identifying every phonetic word boundary by listening was not a realistic task. Therefore, the original 90-row word-sample CSV is preserved as provenance, but it is not a word-level ground-truth dataset.

The migrated utterance reference contains one row per unique line:
- 90 original word-sample rows collapse to 49 unique utterances.
- The same manual start/end pair appears on every selected word from a given line.
- 48 intervals are numeric and marked verified based on the owner's manual review marker.
- The L088 end value is literally `280-350`; it is not auto-corrected and is marked ambiguous in the migrated file until clarified.

This benchmark evaluates **utterance-level boundaries only**. It does not estimate individual word-start or word-end accuracy.

## Files

- `reference/word_timing/scene3_word_timing_annotations.csv` — original user-edited sheet, preserved unchanged.
- `reference/utterance_timing/scene3_utterance_timing_annotations.csv` — migrated, deduplicated utterance-level references.
- `reference/word_timing/scene3_word_timing_sampling_manifest.json` — original sample provenance.
- `supravoice/evaluation/utterance_timing.py` — migration and evaluation logic.
- `scripts/supravoice_prepare_utterance_timing_sample.py` — reproducible migration CLI.
- `scripts/supravoice_evaluate_utterance_timing.py` — evaluation CLI.

The migration retains every original annotation ID in `source_annotation_ids`. It also preserves the exact manual timestamp strings. Invalid or ambiguous values are never guessed.

## What is compared

For each stable `line_id`, the evaluator compares the manual interval with two predictors:

1. **source_window** — the original utterance start/end window supplied to WhisperX (`source_start/source_end` in the alignment JSON; falls back to `start/end`).
2. **aligned_word_envelope** — the earliest start and latest end among the aligned words for that line. This is the phrase-level envelope implied by word alignment.

This split is deliberate. It helps distinguish an inaccurate input segment window from an overly narrow/wide aligned speech envelope. The JSON's top-level line window is not itself a forced-alignment prediction; it is evaluated as the input-window baseline.

## Run the evaluation

From the repository root:

~~~powershell
python scripts\supravoice_evaluate_utterance_timing.py --reference reference\utterance_timing\scene3_utterance_timing_annotations.csv --alignment results\alignment\scene3_whisperx_alignment_reviewed.json --output results\utterance_timing_benchmark\scene3_utterance_timing_evaluation.json
~~~

The report contains start/end MAE, median and P90 absolute error, signed bias, within-50/100/200/300/500-ms boundary rates, duration MAE, coverage, and unmatched line IDs. It reports all verified utterances together and separates lines that came only from representative tokens, only from challenge tokens, or from both groups. These strata describe the original word-sample selection; they are **not** a statistically balanced utterance sample.

## Annotation uncertainty and interpretation

The owner reviewed the utterance boundaries by listening and expects a small amount of human timing uncertainty. That is normal: a manual reference is an operational annotation, not an infinitely precise physical truth. A few milliseconds of discrepancy should not be over-interpreted. The wider tolerance bands show the practical scale of agreement.

A line marked `ambiguous`, `pending`, or `not_present` remains in the coverage summary but is excluded from error metrics. The L088 value `280-350` remains ambiguous until the owner confirms its intended numeric value.

The result is a single-scene engineering diagnostic. It cannot establish word-level forced-alignment accuracy or generalization to another game, language, voice, or audio mix. To benchmark word-level alignment in the future, use a forced aligner or waveform-assisted annotation interface and manually inspect only a small, carefully chosen subset where word boundaries are genuinely consequential. Do not require a human to hand-time every word in a long scene.

## Rebuild the migrated reference

The conversion is deterministic and refuses to overwrite an existing destination unless `--overwrite` is supplied:

~~~powershell
python scripts\supravoice_prepare_utterance_timing_sample.py --source reference\word_timing\scene3_word_timing_annotations.csv --output reference\utterance_timing\scene3_utterance_timing_annotations.csv
~~~

The source word CSV must remain untouched. Do not regenerate or overwrite it.
