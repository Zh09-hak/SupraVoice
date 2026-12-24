# Word-level timing benchmark — legacy infrastructure

## Important status correction (2026-12-24)

The Scene 3 manual annotation sheet
`reference/word_timing/scene3_word_timing_annotations.csv` does **not** contain
individual word boundaries. The project owner clarified that the recorded intervals
are whole-utterance start/end times. The 90 rows contain repeated line-level intervals
for 49 unique utterances.

**Do not run**
`scripts/supravoice_evaluate_word_timing.py` against that CSV. Doing so would
incorrectly compare an utterance-wide interval against every individual word and
produce meaningless word-timing metrics.

The correct Scene 3 reference and evaluation are documented in
[`UTTERANCE_TIMING_BENCHMARK.md`](UTTERANCE_TIMING_BENCHMARK.md).

## What remains here

The reusable word-level evaluator and deterministic sample builder are retained as
future infrastructure. They may be used only after collecting genuine per-word
reference intervals with a suitable waveform-assisted annotation workflow and
marking each individual word row accordingly.

A few words may be manually spot-checked in future work, but the project must not
require a person to hand-time hundreds of word boundaries by listening alone.
No Scene 3 word-level accuracy result has been established by the current manual
annotation work.
