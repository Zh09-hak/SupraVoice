# Independent word-timing benchmark

## Purpose and status

This benchmark compares forced-alignment word boundaries with independently annotated source-audio boundaries. WhisperX scores are not ground truth.

The initial Scene 3 annotation batch contains 90 words:
- 60 representative words, sampled six per each of ten equal-duration timeline bins.
- 30 challenge words, enriched with low-score cases, owner-confirmed overlap words, very short predicted intervals, and lexical stress cases.

The annotation sheet contains no model-predicted word starts/ends or alignment scores. It includes only the token, corrected utterance text, stable IDs, and line-level context windows. Keep the alignment JSON and sampling manifest closed while drawing manual boundaries.

## Files

- reference/word_timing/scene3_word_timing_annotations.csv — editable annotation sheet; all rows start pending.
- reference/word_timing/scene3_word_timing_sampling_manifest.json — deterministic sample provenance and challenge-selection metadata.
- supravoice/evaluation/word_timing.py — reusable evaluator.
- scripts/supravoice_prepare_word_timing_sample.py — deterministic sample builder.
- scripts/supravoice_evaluate_word_timing.py — evaluation CLI.

The corrected transcript, alignment, and owner overlap review remain unchanged. The sampling manifest records source blob SHAs.

## Manual annotation procedure

1. Open the exact original source WAV named in the CSV (currently samples/fmv_0391_channel03.wav) in Audacity or Praat. Do not time against a re-encoded copy with a shifted timeline.
2. Work from the original audio and transcript text in the CSV. Do not open scene3_whisperx_alignment_reviewed.json, the L010 recheck JSON, or any table containing predicted word-level timestamps before completing the manual reference.
3. Find the utterance using line_start_seconds, line_end_seconds, and context_start_seconds/context_end_seconds. Zoom into the waveform and listen repeatedly.
4. Enter the audible word onset in reference_start_seconds and its end in reference_end_seconds, in seconds on the original source timeline. Three decimal places are sufficient.
5. Set reference_status=verified only when both boundaries are defensible. Use ambiguous when speech is audible but a boundary cannot be placed reliably. Use not_present if the listed token is not actually audible. Leave unreviewed rows pending.
6. Add reviewer and notes where useful. Never force intervals to be sequential: genuine overlapping speech is allowed.

### Boundary convention

Mark the first audible phonetic evidence belonging to the word and the last audible phonetic material belonging to it. Exclude preceding/following silence and unrelated breaths or other-speaker sounds. Apply a consistent convention for plosives and fricatives. When coarticulation makes a boundary genuinely indeterminate, mark ambiguous rather than inventing precision.

For words at utterance starts/ends, do not snap boundaries to the line window if sound begins earlier or ends later. For simultaneous speech, annotate each word independently; intervals may overlap.

Work in small batches (10–15 rows) and save the CSV after each batch. Do not change line_id or word_index: these are stable join keys.

## Evaluate after annotation

From the repository root:

~~~powershell
python scripts\supravoice_evaluate_word_timing.py --reference reference\word_timing\scene3_word_timing_annotations.csv --alignment results\alignment\scene3_whisperx_alignment_reviewed.json --output results\word_timing_benchmark\scene3_word_timing_evaluation.json
~~~

Only rows marked verified enter timing metrics. Pending, ambiguous, and not_present rows remain counted but are excluded. The evaluator matches by stable (line_id, word_index), then verifies normalized token text. Token mismatches are reported, not silently scored.

Representative and challenge metrics are reported separately. Do not combine them into one unweighted accuracy headline: the challenge set is deliberately enriched for difficult examples.

## Metrics

All boundary errors are in milliseconds:
- Start MAE and end MAE: mean absolute onset/offset error.
- Median and P90 absolute error: typical and tail error.
- Signed bias: predicted boundary minus manual boundary; positive means late, negative means early.
- Within 50 / 100 / 200 ms: percentage of individual boundaries inside each tolerance.
- Word coverage: verified reference words with a matching valid prediction divided by all verified reference words.

The report separates start/end boundaries and also pools both. It includes duration MAE and unmatched/mismatched records. A token mismatch is not scored.

## Interpretation and limitations

- Alignment score is diagnostic only; never a probability or timing-error estimate.
- Several words may come from the same utterance; observations are not statistically independent. Treat this as an engineering benchmark, not a population estimate.
- Scene 3 cannot establish cross-game, cross-language, or cross-channel generalization.
- Boundary conventions affect measured error. Keep the same convention for all words and later model comparisons.
- Manual reference annotation has uncertainty. If repeated listening does not resolve a boundary, use ambiguous.
- Do not promote alignment output to production TTS timing until the representative subset demonstrates acceptable error and coverage.

The current batch is a prepared reference sheet, not an evaluation result. No timing metrics exist until manual annotations are completed.

## Rebuild before annotation only

The sample can be recreated using the deterministic builder:

~~~powershell
python scripts\supravoice_prepare_word_timing_sample.py --alignment results\alignment\scene3_whisperx_alignment_reviewed.json --transcript results\dub\scene3_dub_script_corrected.csv --overlap-review results\alignment\scene3_word_overlap_review.json --output reference\word_timing\scene3_word_timing_annotations.csv --manifest-output reference\word_timing\scene3_word_timing_sampling_manifest.json --scene-id scene3 --seed 20261220
~~~

The builder refuses to overwrite existing files unless --overwrite is supplied. Do not regenerate the sheet after manual labels have been entered.
