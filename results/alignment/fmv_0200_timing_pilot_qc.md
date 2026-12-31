# Alignment Quality Control

- Audio: fmv_0200_channel03_full.wav
- Model: WAV2VEC2_ASR_BASE_960H
- Language/device: en / cpu
- Manifest: fmv_0200_timing_pilot_input.csv
- Crop-edge threshold: 0.1 s
- Low-score threshold: 0.5
- Boundary-word context: 0.15 s

## Summary

| Metric | Count |
|---|---:|
| Records | 15 |
| Words | 207 |
| Low-score words | 34 |
| Records near crop start | 1 |
| Records near crop end | 0 |
| Low-score boundary words near crop start | 2 |
| Low-score boundary words near crop end | 0 |
| Records with warnings | 11 |
| Total warnings | 37 |

## Records requiring review

### GT001 — aligned

- Words: 5; crop margins: start=0.344 s, end=0.466 s
- **LOW_ALIGNMENT_SCORE** ("Well,", index 0): Word score is below the diagnostic review threshold.; score=0.1
- **LOW_ALIGNMENT_SCORE** ("it?", index 4): Word score is below the diagnostic review threshold.; score=0.48

### GT005 — aligned

- Words: 11; crop margins: start=0.221 s, end=0.262 s
- **LOW_ALIGNMENT_SCORE** ("ain't", index 1): Word score is below the diagnostic review threshold.; score=0.369
- **LOW_ALIGNMENT_SCORE** ("hooker", index 3): Word score is below the diagnostic review threshold.; score=0.4
- **LOW_ALIGNMENT_SCORE** ("is", index 4): Word score is below the diagnostic review threshold.; score=0.191
- **LOW_ALIGNMENT_SCORE** ("stepping", index 6): Word score is below the diagnostic review threshold.; score=0.463

### GT018 — aligned

- Words: 6; crop margins: start=0.4419 s, end=0.5821 s
- **LOW_ALIGNMENT_SCORE** ("pourin'", index 1): Word score is below the diagnostic review threshold.; score=0.431
- **LOW_ALIGNMENT_SCORE** ("of", index 4): Word score is below the diagnostic review threshold.; score=0.002

### GT021 — aligned

- Words: 23; crop margins: start=0.3409 s, end=0.1201 s
- **LOW_ALIGNMENT_SCORE** ("the", index 7): Word score is below the diagnostic review threshold.; score=0.127

### GT029 — aligned

- Words: 4; crop margins: start=-0.0001 s, end=1.6541 s
- **LOW_ALIGNMENT_SCORE** ("They", index 0): Word score is below the diagnostic review threshold.; score=0.124
- **LOW_ALIGNMENT_SCORE** ("all", index 1): Word score is below the diagnostic review threshold.; score=0.088
- **LOW_ALIGNMENT_SCORE** ("same?", index 3): Word score is below the diagnostic review threshold.; score=0.467
- **CROP_EDGE_START**: The first aligned word begins before the recorded audio crop boundary.; margin=-0.0001 s
- **LOW_SCORE_NEAR_CROP_START** ("They", index 0): The first aligned word is near the crop start and has a low alignment score.; margin=-0.0001 s

### GT035 — aligned

- Words: 16; crop margins: start=0.1409 s, end=0.6831 s
- **LOW_ALIGNMENT_SCORE** ("You", index 0): Word score is below the diagnostic review threshold.; score=0.444
- **LOW_ALIGNMENT_SCORE** ("know", index 1): Word score is below the diagnostic review threshold.; score=0.065
- **LOW_ALIGNMENT_SCORE** ("Lincoln,", index 3): Word score is below the diagnostic review threshold.; score=0.498
- **LOW_ALIGNMENT_SCORE** ("you're", index 4): Word score is below the diagnostic review threshold.; score=0.141
- **LOW_ALIGNMENT_SCORE** ("ever", index 11): Word score is below the diagnostic review threshold.; score=0.46
- **LOW_SCORE_NEAR_CROP_START** ("You", index 0): The first aligned word is near the crop start and has a low alignment score.; margin=0.1409 s

### GT043 — aligned

- Words: 10; crop margins: start=0.402 s, end=0.483 s
- **LOW_ALIGNMENT_SCORE** ("have", index 6): Word score is below the diagnostic review threshold.; score=0.084
- **LOW_ALIGNMENT_SCORE** ("made", index 7): Word score is below the diagnostic review threshold.; score=0.47

### GT048 — aligned

- Words: 12; crop margins: start=0.401 s, end=0.522 s
- **LOW_ALIGNMENT_SCORE** ("this", index 3): Word score is below the diagnostic review threshold.; score=0.494
- **LOW_ALIGNMENT_SCORE** ("your", index 9): Word score is below the diagnostic review threshold.; score=0.308

### GT059 — aligned

- Words: 32; crop margins: start=0.36 s, end=0.441 s
- **LOW_ALIGNMENT_SCORE** ("isn't", index 1): Word score is below the diagnostic review threshold.; score=0.376
- **LOW_ALIGNMENT_SCORE** ("bastard", index 15): Word score is below the diagnostic review threshold.; score=0.373

### GT061 — aligned

- Words: 10; crop margins: start=0.381 s, end=0.501 s
- **LOW_ALIGNMENT_SCORE** ("to", index 4): Word score is below the diagnostic review threshold.; score=0.427

### GT063 — aligned

- Words: 22; crop margins: start=0.38 s, end=0.5 s
- **LOW_ALIGNMENT_SCORE** ("You", index 0): Word score is below the diagnostic review threshold.; score=0
- **LOW_ALIGNMENT_SCORE** ("taught", index 1): Word score is below the diagnostic review threshold.; score=0.299
- **LOW_ALIGNMENT_SCORE** ("fight", index 10): Word score is below the diagnostic review threshold.; score=0.489
- **LOW_ALIGNMENT_SCORE** ("Problem", index 12): Word score is below the diagnostic review threshold.; score=0.425
- **LOW_ALIGNMENT_SCORE** ("that", index 14): Word score is below the diagnostic review threshold.; score=0.49
- **LOW_ALIGNMENT_SCORE** ("don't", index 15): Word score is below the diagnostic review threshold.; score=0.449
- **LOW_ALIGNMENT_SCORE** ("in", index 18): Word score is below the diagnostic review threshold.; score=0.001
- **LOW_ALIGNMENT_SCORE** ("the", index 19): Word score is below the diagnostic review threshold.; score=0.459
- **LOW_ALIGNMENT_SCORE** ("real", index 20): Word score is below the diagnostic review threshold.; score=0.487
- **LOW_ALIGNMENT_SCORE** ("world.", index 21): Word score is below the diagnostic review threshold.; score=0.42

## Interpretation

This is a diagnostic report, not an automatic acceptance/rejection decision. Alignment scores are not calibrated probabilities, and no timestamps were modified.
