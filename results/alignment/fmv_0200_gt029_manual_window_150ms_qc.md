# Alignment Quality Control

- Audio: fmv_0200_channel03_full.wav
- Model: WAV2VEC2_ASR_BASE_960H
- Language/device: en / cpu
- Manifest: fmv_0200_gt029_manual_window_recheck.csv
- Crop-edge threshold: 0.1 s
- Low-score threshold: 0.5
- Boundary-word context: 0.15 s

## Summary

| Metric | Count |
|---|---:|
| Records | 1 |
| Words | 4 |
| Low-score words | 1 |
| Records near crop start | 0 |
| Records near crop end | 0 |
| Low-score boundary words near crop start | 0 |
| Low-score boundary words near crop end | 0 |
| Records with warnings | 1 |
| Total warnings | 1 |

## Records requiring review

### GT029 — aligned

- Words: 4; crop margins: start=0.121 s, end=0.121 s
- **LOW_ALIGNMENT_SCORE** ("the", index 2): Word score is below the diagnostic review threshold.; score=0.032

## Interpretation

This is a diagnostic report, not an automatic acceptance/rejection decision. Alignment scores are not calibrated probabilities, and no timestamps were modified.
