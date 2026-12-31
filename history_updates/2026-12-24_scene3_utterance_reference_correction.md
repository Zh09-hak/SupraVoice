# 2026-12-24 — Scene 3 utterance reference correction

The owner corrected both source annotation rows WT089 and WT090:
- `scene3_L088` start: 278.100 s
- `scene3_L088` end: 280.350 s

The utterance-level reference was regenerated from the current word-sample CSV. The original 90-row file remains untouched. The migrated reference contains 49 unique utterances, all 49 verified. L088 is no longer ambiguous.

The evaluation report was regenerated using the existing corrected WhisperX alignment JSON; no ASR or forced-alignment run was repeated. It compares:
- source input windows against the manual utterance spans;
- earliest aligned word starts/latest aligned word ends against the manual utterance spans.

The current metrics and the largest per-line residuals are recorded in `results/utterance_timing_benchmark/scene3_utterance_timing_evaluation.json`.

Next: manually audit the largest residuals against the original WAV, then add a small utterance-level sample from another reviewed scene to test cross-scene transfer. Do not claim word-level accuracy from this utterance-level reference.
