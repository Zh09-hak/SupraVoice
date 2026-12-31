# Alignment Quality Control

- Audio: fmv_0391_channel03.wav
- Model: WAV2VEC2_ASR_BASE_960H
- Language/device: en / cpu
- Manifest: scene3_dub_script_corrected.csv
- Crop-edge threshold: 0.1 s
- Low-score threshold: 0.5
- Boundary-word context: 0.15 s

## Summary

| Metric | Count |
|---|---:|
| Records | 88 |
| Words | 716 |
| Low-score words | 125 |
| Records near crop start | 15 |
| Records near crop end | 16 |
| Low-score boundary words near crop start | 11 |
| Low-score boundary words near crop end | 8 |
| Records with warnings | 64 |
| Total warnings | 184 |

## Records requiring review

### scene3_L001 — aligned

- Words: 7; crop margins: start=0.242 s, end=0.242 s
- **LOW_ALIGNMENT_SCORE** ("what", index 4): Word score is below the diagnostic review threshold.; score=0.49

### scene3_L002 — aligned

- Words: 15; crop margins: start=0.241 s, end=0 s
- **LOW_ALIGNMENT_SCORE** ("ambushed", index 13): Word score is below the diagnostic review threshold.; score=0.496
- **LOW_ALIGNMENT_SCORE** ("us.", index 14): Word score is below the diagnostic review threshold.; score=0.442
- **CROP_EDGE_END**: The last aligned word is at or very near the end of the audio crop.; margin=0 s
- **LOW_SCORE_NEAR_CROP_END** ("us.", index 14): The last aligned word is near the crop end and has a low alignment score.; margin=0 s
- **CROSS_UTTERANCE_WORD_OVERLAP**: Record participates in a cross-utterance word-overlap candidate.

### scene3_L003 — aligned

- Words: 5; crop margins: start=0.101 s, end=0.202 s
- **LOW_ALIGNMENT_SCORE** ("were", index 2): Word score is below the diagnostic review threshold.; score=0.427
- **CROSS_UTTERANCE_WORD_OVERLAP**: Record participates in a cross-utterance word-overlap candidate.

### scene3_L005 — aligned

- Words: 11; crop margins: start=0.242 s, end=0 s
- **LOW_ALIGNMENT_SCORE** ("It's", index 0): Word score is below the diagnostic review threshold.; score=0.098
- **LOW_ALIGNMENT_SCORE** ("not", index 1): Word score is below the diagnostic review threshold.; score=0.001
- **LOW_ALIGNMENT_SCORE** ("fucking", index 3): Word score is below the diagnostic review threshold.; score=0.481
- **LOW_ALIGNMENT_SCORE** ("understand", index 9): Word score is below the diagnostic review threshold.; score=0.066
- **LOW_ALIGNMENT_SCORE** ("that.", index 10): Word score is below the diagnostic review threshold.; score=0.187
- **CROP_EDGE_END**: The last aligned word is at or very near the end of the audio crop.; margin=0 s
- **LOW_SCORE_NEAR_CROP_END** ("that.", index 10): The last aligned word is near the crop end and has a low alignment score.; margin=0 s

### scene3_L006 — aligned

- Words: 10; crop margins: start=0.02 s, end=0 s
- **LOW_ALIGNMENT_SCORE** ("well,", index 1): Word score is below the diagnostic review threshold.; score=0.387
- **LOW_ALIGNMENT_SCORE** ("problem.", index 9): Word score is below the diagnostic review threshold.; score=0.473
- **CROP_EDGE_START**: The first aligned word is at or very near the start of the audio crop.; margin=0.02 s
- **CROP_EDGE_END**: The last aligned word is at or very near the end of the audio crop.; margin=0 s
- **LOW_SCORE_NEAR_CROP_END** ("problem.", index 9): The last aligned word is near the crop end and has a low alignment score.; margin=0 s

### scene3_L007 — aligned

- Words: 6; crop margins: start=0 s, end=0.102 s
- **LOW_ALIGNMENT_SCORE** ("What", index 0): Word score is below the diagnostic review threshold.; score=0.209
- **LOW_ALIGNMENT_SCORE** ("the", index 1): Word score is below the diagnostic review threshold.; score=0.007
- **CROP_EDGE_START**: The first aligned word is at or very near the start of the audio crop.; margin=0 s
- **LOW_SCORE_NEAR_CROP_START** ("What", index 0): The first aligned word is near the crop start and has a low alignment score.; margin=0 s

### scene3_L009 — aligned

- Words: 10; crop margins: start=0.342 s, end=0.242 s
- **LOW_ALIGNMENT_SCORE** ("isn't", index 2): Word score is below the diagnostic review threshold.; score=0.447
- **CROSS_UTTERANCE_WORD_OVERLAP**: Record participates in a cross-utterance word-overlap candidate.

### scene3_L010 — aligned

- Words: 9; crop margins: start=0.02 s, end=0.142 s
- **LOW_ALIGNMENT_SCORE** ("What", index 0): Word score is below the diagnostic review threshold.; score=0
- **LOW_ALIGNMENT_SCORE** ("to", index 7): Word score is below the diagnostic review threshold.; score=0.414
- **LOW_ALIGNMENT_SCORE** ("me?", index 8): Word score is below the diagnostic review threshold.; score=0.473
- **CROP_EDGE_START**: The first aligned word is at or very near the start of the audio crop.; margin=0.02 s
- **LOW_SCORE_NEAR_CROP_START** ("What", index 0): The first aligned word is near the crop start and has a low alignment score.; margin=0.02 s
- **LOW_SCORE_NEAR_CROP_END** ("me?", index 8): The last aligned word is near the crop end and has a low alignment score.; margin=0.142 s
- **CROSS_UTTERANCE_WORD_OVERLAP**: Record participates in a cross-utterance word-overlap candidate.

### scene3_L011 — aligned

- Words: 5; crop margins: start=0.041 s, end=0.284 s
- **LOW_ALIGNMENT_SCORE** ("Put", index 0): Word score is below the diagnostic review threshold.; score=0.18
- **CROP_EDGE_START**: The first aligned word is at or very near the start of the audio crop.; margin=0.041 s
- **LOW_SCORE_NEAR_CROP_START** ("Put", index 0): The first aligned word is near the crop start and has a low alignment score.; margin=0.041 s

### scene3_L012 — aligned

- Words: 23; crop margins: start=0.382 s, end=0.121 s
- **LOW_ALIGNMENT_SCORE** ("gonna", index 1): Word score is below the diagnostic review threshold.; score=0.37
- **LOW_ALIGNMENT_SCORE** ("I", index 12): Word score is below the diagnostic review threshold.; score=0.036
- **LOW_ALIGNMENT_SCORE** ("don't", index 13): Word score is below the diagnostic review threshold.; score=0.131
- **LOW_ALIGNMENT_SCORE** ("to", index 15): Word score is below the diagnostic review threshold.; score=0.495
- **LOW_ALIGNMENT_SCORE** ("hear", index 16): Word score is below the diagnostic review threshold.; score=0.249
- **LOW_ALIGNMENT_SCORE** ("any", index 17): Word score is below the diagnostic review threshold.; score=0
- **LOW_ALIGNMENT_SCORE** ("of", index 19): Word score is below the diagnostic review threshold.; score=0.012
- **LOW_ALIGNMENT_SCORE** ("this", index 20): Word score is below the diagnostic review threshold.; score=0.345

### scene3_L013 — aligned

- Words: 3; crop margins: start=0.081 s, end=0.122 s
- **CROP_EDGE_START**: The first aligned word is at or very near the start of the audio crop.; margin=0.081 s

### scene3_L014 — aligned

- Words: 7; crop margins: start=0.02 s, end=0.161 s
- **CROP_EDGE_START**: The first aligned word is at or very near the start of the audio crop.; margin=0.02 s

### scene3_L016 — aligned

- Words: 16; crop margins: start=0.241 s, end=0.261 s
- **LOW_ALIGNMENT_SCORE** ("him", index 14): Word score is below the diagnostic review threshold.; score=0.448

### scene3_L017 — aligned

- Words: 2; crop margins: start=0.205 s, end=0.021 s
- **CROP_EDGE_END**: The last aligned word is at or very near the end of the audio crop.; margin=0.021 s

### scene3_L018 — aligned

- Words: 11; crop margins: start=0.202 s, end=0 s
- **LOW_ALIGNMENT_SCORE** ("trust", index 8): Word score is below the diagnostic review threshold.; score=0.186
- **LOW_ALIGNMENT_SCORE** ("these", index 9): Word score is below the diagnostic review threshold.; score=0.407
- **LOW_ALIGNMENT_SCORE** ("two.", index 10): Word score is below the diagnostic review threshold.; score=0.142
- **CROP_EDGE_END**: The last aligned word is at or very near the end of the audio crop.; margin=0 s
- **LOW_SCORE_NEAR_CROP_END** ("two.", index 10): The last aligned word is near the crop end and has a low alignment score.; margin=0 s
- **CROSS_UTTERANCE_WORD_OVERLAP**: Record participates in a cross-utterance word-overlap candidate.

### scene3_L019 — aligned

- Words: 6; crop margins: start=0.122 s, end=0.02 s
- **LOW_ALIGNMENT_SCORE** ("Then,", index 0): Word score is below the diagnostic review threshold.; score=0.375
- **LOW_ALIGNMENT_SCORE** ("get", index 1): Word score is below the diagnostic review threshold.; score=0.38
- **LOW_ALIGNMENT_SCORE** ("the", index 2): Word score is below the diagnostic review threshold.; score=0.224
- **CROP_EDGE_END**: The last aligned word is at or very near the end of the audio crop.; margin=0.02 s
- **LOW_SCORE_NEAR_CROP_START** ("Then,", index 0): The first aligned word is near the crop start and has a low alignment score.; margin=0.122 s
- **CROSS_UTTERANCE_WORD_OVERLAP**: Record participates in a cross-utterance word-overlap candidate.

### scene3_L020 — aligned

- Words: 6; crop margins: start=0.081 s, end=0.061 s
- **LOW_ALIGNMENT_SCORE** ("It's", index 0): Word score is below the diagnostic review threshold.; score=0.315
- **CROP_EDGE_START**: The first aligned word is at or very near the start of the audio crop.; margin=0.081 s
- **CROP_EDGE_END**: The last aligned word is at or very near the end of the audio crop.; margin=0.061 s
- **LOW_SCORE_NEAR_CROP_START** ("It's", index 0): The first aligned word is near the crop start and has a low alignment score.; margin=0.081 s
- **CROSS_UTTERANCE_WORD_OVERLAP**: Record participates in a cross-utterance word-overlap candidate.

### scene3_L021 — aligned

- Words: 4; crop margins: start=0.02 s, end=0.265 s
- **CROP_EDGE_START**: The first aligned word is at or very near the start of the audio crop.; margin=0.02 s

### scene3_L022 — aligned

- Words: 1; crop margins: start=0.062 s, end=0.289 s
- **CROP_EDGE_START**: The first aligned word is at or very near the start of the audio crop.; margin=0.062 s

### scene3_L024 — aligned

- Words: 25; crop margins: start=0.0999 s, end=0.3811 s
- **LOW_ALIGNMENT_SCORE** ("But", index 0): Word score is below the diagnostic review threshold.; score=0.167
- **LOW_ALIGNMENT_SCORE** ("killed", index 11): Word score is below the diagnostic review threshold.; score=0.344
- **LOW_ALIGNMENT_SCORE** ("and", index 13): Word score is below the diagnostic review threshold.; score=0.332
- **LOW_ALIGNMENT_SCORE** ("your", index 20): Word score is below the diagnostic review threshold.; score=0.494
- **CROP_EDGE_START**: The first aligned word is at or very near the start of the audio crop.; margin=0.0999 s
- **LOW_SCORE_NEAR_CROP_START** ("But", index 0): The first aligned word is near the crop start and has a low alignment score.; margin=0.0999 s

### scene3_L025 — aligned

- Words: 12; crop margins: start=0.242 s, end=0.101 s
- **LOW_ALIGNMENT_SCORE** ("to", index 5): Word score is below the diagnostic review threshold.; score=0.363
- **LOW_ALIGNMENT_SCORE** ("and", index 10): Word score is below the diagnostic review threshold.; score=0.234

### scene3_L026 — aligned

- Words: 10; crop margins: start=0.182 s, end=0.06 s
- **LOW_ALIGNMENT_SCORE** ("you", index 5): Word score is below the diagnostic review threshold.; score=0.491
- **CROP_EDGE_END**: The last aligned word is at or very near the end of the audio crop.; margin=0.06 s

### scene3_L028 — aligned

- Words: 16; crop margins: start=0.281 s, end=0.703 s
- **LOW_ALIGNMENT_SCORE** ("getting", index 8): Word score is below the diagnostic review threshold.; score=0.331

### scene3_L029 — aligned

- Words: 14; crop margins: start=0.1409 s, end=0.4221 s
- **LOW_ALIGNMENT_SCORE** ("Now", index 0): Word score is below the diagnostic review threshold.; score=0.222
- **LOW_ALIGNMENT_SCORE** ("if", index 1): Word score is below the diagnostic review threshold.; score=0.011
- **LOW_ALIGNMENT_SCORE** ("we're", index 2): Word score is below the diagnostic review threshold.; score=0.085
- **LOW_SCORE_NEAR_CROP_START** ("Now", index 0): The first aligned word is near the crop start and has a low alignment score.; margin=0.1409 s

### scene3_L030 — aligned

- Words: 25; crop margins: start=0.2809 s, end=0.1601 s
- **LOW_ALIGNMENT_SCORE** ("need", index 12): Word score is below the diagnostic review threshold.; score=0.252
- **LOW_ALIGNMENT_SCORE** ("to", index 13): Word score is below the diagnostic review threshold.; score=0.482

### scene3_L031 — aligned

- Words: 8; crop margins: start=0.2019 s, end=0.3231 s
- **LOW_ALIGNMENT_SCORE** ("It's", index 0): Word score is below the diagnostic review threshold.; score=0.456
- **LOW_ALIGNMENT_SCORE** ("in", index 6): Word score is below the diagnostic review threshold.; score=0.243
- **LOW_ALIGNMENT_SCORE** ("'Nam", index 7): Word score is below the diagnostic review threshold.; score=0.387

### scene3_L032 — aligned

- Words: 20; crop margins: start=0.301 s, end=0.361 s
- **LOW_ALIGNMENT_SCORE** ("of", index 10): Word score is below the diagnostic review threshold.; score=0.247
- **LOW_ALIGNMENT_SCORE** ("But", index 14): Word score is below the diagnostic review threshold.; score=0.329
- **LOW_ALIGNMENT_SCORE** ("let's", index 15): Word score is below the diagnostic review threshold.; score=0.422
- **LOW_ALIGNMENT_SCORE** ("not", index 16): Word score is below the diagnostic review threshold.; score=0.201

### scene3_L033 — aligned

- Words: 11; crop margins: start=0.242 s, end=0.363 s
- **LOW_ALIGNMENT_SCORE** ("out", index 4): Word score is below the diagnostic review threshold.; score=0.161

### scene3_L035 — aligned

- Words: 3; crop margins: start=0.284 s, end=0.02 s
- **LOW_ALIGNMENT_SCORE** ("traffic.", index 2): Word score is below the diagnostic review threshold.; score=0.418
- **CROP_EDGE_END**: The last aligned word is at or very near the end of the audio crop.; margin=0.02 s
- **LOW_SCORE_NEAR_CROP_END** ("traffic.", index 2): The last aligned word is near the crop end and has a low alignment score.; margin=0.02 s
- **CROSS_UTTERANCE_WORD_OVERLAP**: Record participates in a cross-utterance word-overlap candidate.

### scene3_L036 — aligned

- Words: 8; crop margins: start=0.0199 s, end=0.1621 s
- **LOW_ALIGNMENT_SCORE** ("And", index 0): Word score is below the diagnostic review threshold.; score=0.418
- **LOW_ALIGNMENT_SCORE** ("do", index 2): Word score is below the diagnostic review threshold.; score=0
- **LOW_ALIGNMENT_SCORE** ("after?", index 7): Word score is below the diagnostic review threshold.; score=0.461
- **CROP_EDGE_START**: The first aligned word is at or very near the start of the audio crop.; margin=0.0199 s
- **LOW_SCORE_NEAR_CROP_START** ("And", index 0): The first aligned word is near the crop start and has a low alignment score.; margin=0.0199 s
- **CROSS_UTTERANCE_WORD_OVERLAP**: Record participates in a cross-utterance word-overlap candidate.

### scene3_L037 — aligned

- Words: 12; crop margins: start=0.2209 s, end=0.0001 s
- **LOW_ALIGNMENT_SCORE** ("gonna", index 3): Word score is below the diagnostic review threshold.; score=0.456
- **CROP_EDGE_END**: The last aligned word is at or very near the end of the audio crop.; margin=0.0001 s

### scene3_L038 — aligned

- Words: 2; crop margins: start=0 s, end=0.244 s
- **LOW_ALIGNMENT_SCORE** ("Cassandra's", index 0): Word score is below the diagnostic review threshold.; score=0.428
- **CROP_EDGE_START**: The first aligned word is at or very near the start of the audio crop.; margin=0 s
- **LOW_SCORE_NEAR_CROP_START** ("Cassandra's", index 0): The first aligned word is near the crop start and has a low alignment score.; margin=0 s

### scene3_L040 — aligned

- Words: 14; crop margins: start=0.383 s, end=0.101 s
- **LOW_ALIGNMENT_SCORE** ("will", index 4): Word score is below the diagnostic review threshold.; score=0.086
- **LOW_ALIGNMENT_SCORE** ("we'd", index 8): Word score is below the diagnostic review threshold.; score=0.348
- **LOW_ALIGNMENT_SCORE** ("right", index 9): Word score is below the diagnostic review threshold.; score=0.317

### scene3_L041 — aligned

- Words: 7; crop margins: start=0.061 s, end=0.444 s
- **LOW_ALIGNMENT_SCORE** ("So,", index 0): Word score is below the diagnostic review threshold.; score=0
- **LOW_ALIGNMENT_SCORE** ("first", index 1): Word score is below the diagnostic review threshold.; score=0.233
- **CROP_EDGE_START**: The first aligned word is at or very near the start of the audio crop.; margin=0.061 s
- **LOW_SCORE_NEAR_CROP_START** ("So,", index 0): The first aligned word is near the crop start and has a low alignment score.; margin=0.061 s

### scene3_L042 — aligned

- Words: 14; crop margins: start=0.201 s, end=0.1 s
- **LOW_ALIGNMENT_SCORE** ("as", index 1): Word score is below the diagnostic review threshold.; score=0.32
- **CROP_EDGE_END**: The last aligned word is at or very near the end of the audio crop.; margin=0.1 s

### scene3_L043 — aligned

- Words: 8; crop margins: start=0.262 s, end=0.302 s
- **LOW_ALIGNMENT_SCORE** ("and", index 3): Word score is below the diagnostic review threshold.; score=0.382

### scene3_L044 — aligned

- Words: 6; crop margins: start=0.322 s, end=0.584 s
- **LOW_ALIGNMENT_SCORE** ("Markano", index 0): Word score is below the diagnostic review threshold.; score=0.494

### scene3_L045 — aligned

- Words: 7; crop margins: start=0.243 s, end=0.02 s
- **LOW_ALIGNMENT_SCORE** ("him.", index 6): Word score is below the diagnostic review threshold.; score=0.452
- **CROP_EDGE_END**: The last aligned word is at or very near the end of the audio crop.; margin=0.02 s
- **LOW_SCORE_NEAR_CROP_END** ("him.", index 6): The last aligned word is near the crop end and has a low alignment score.; margin=0.02 s

### scene3_L046 — aligned

- Words: 12; crop margins: start=0 s, end=0.241 s
- **LOW_ALIGNMENT_SCORE** ("Hold", index 0): Word score is below the diagnostic review threshold.; score=0.002
- **LOW_ALIGNMENT_SCORE** ("on.", index 1): Word score is below the diagnostic review threshold.; score=0.333
- **LOW_ALIGNMENT_SCORE** ("What", index 2): Word score is below the diagnostic review threshold.; score=0.433
- **CROP_EDGE_START**: The first aligned word is at or very near the start of the audio crop.; margin=0 s
- **LOW_SCORE_NEAR_CROP_START** ("Hold", index 0): The first aligned word is near the crop start and has a low alignment score.; margin=0 s

### scene3_L047 — aligned

- Words: 5; crop margins: start=0.303 s, end=0.364 s
- **LOW_ALIGNMENT_SCORE** ("it's", index 1): Word score is below the diagnostic review threshold.; score=0.241

### scene3_L048 — aligned

- Words: 8; crop margins: start=0.323 s, end=0.181 s
- **LOW_ALIGNMENT_SCORE** ("who", index 2): Word score is below the diagnostic review threshold.; score=0.325

### scene3_L050 — aligned

- Words: 9; crop margins: start=0.242 s, end=0.323 s
- **LOW_ALIGNMENT_SCORE** ("it.", index 8): Word score is below the diagnostic review threshold.; score=0.333

### scene3_L051 — aligned

- Words: 6; crop margins: start=0.283 s, end=0.283 s
- **LOW_ALIGNMENT_SCORE** ("it.", index 5): Word score is below the diagnostic review threshold.; score=0.336

### scene3_L052 — aligned

- Words: 3; crop margins: start=0.328 s, end=0 s
- **LOW_ALIGNMENT_SCORE** ("One", index 0): Word score is below the diagnostic review threshold.; score=0.464
- **LOW_ALIGNMENT_SCORE** ("thing", index 2): Word score is below the diagnostic review threshold.; score=0.06
- **CROP_EDGE_END**: The last aligned word is at or very near the end of the audio crop.; margin=0 s
- **LOW_SCORE_NEAR_CROP_END** ("thing", index 2): The last aligned word is near the crop end and has a low alignment score.; margin=0 s

### scene3_L053 — aligned

- Words: 10; crop margins: start=0.3429 s, end=0.3021 s
- **LOW_ALIGNMENT_SCORE** ("Y'all", index 0): Word score is below the diagnostic review threshold.; score=0.15
- **LOW_ALIGNMENT_SCORE** ("know", index 1): Word score is below the diagnostic review threshold.; score=0.186
- **LOW_ALIGNMENT_SCORE** ("building", index 3): Word score is below the diagnostic review threshold.; score=0.49

### scene3_L055 — aligned

- Words: 4; crop margins: start=0.344 s, end=0.506 s
- **LOW_ALIGNMENT_SCORE** ("He's", index 0): Word score is below the diagnostic review threshold.; score=0.247

### scene3_L056 — aligned

- Words: 8; crop margins: start=0.504 s, end=0.302 s
- **LOW_ALIGNMENT_SCORE** ("it", index 2): Word score is below the diagnostic review threshold.; score=0.26
- **LOW_ALIGNMENT_SCORE** ("so", index 3): Word score is below the diagnostic review threshold.; score=0.038

### scene3_L057 — aligned

- Words: 8; crop margins: start=0.404 s, end=0.081 s
- **CROP_EDGE_END**: The last aligned word is at or very near the end of the audio crop.; margin=0.081 s

### scene3_L058 — aligned

- Words: 13; crop margins: start=0.0199 s, end=0.1211 s
- **LOW_ALIGNMENT_SCORE** ("when", index 1): Word score is below the diagnostic review threshold.; score=0.482
- **LOW_ALIGNMENT_SCORE** ("what", index 5): Word score is below the diagnostic review threshold.; score=0.453
- **LOW_ALIGNMENT_SCORE** ("we're", index 6): Word score is below the diagnostic review threshold.; score=0.263
- **LOW_ALIGNMENT_SCORE** ("it'll", index 9): Word score is below the diagnostic review threshold.; score=0.22
- **CROP_EDGE_START**: The first aligned word is at or very near the start of the audio crop.; margin=0.0199 s

### scene3_L063 — aligned

- Words: 5; crop margins: start=0.344 s, end=0.323 s
- **LOW_ALIGNMENT_SCORE** ("the", index 2): Word score is below the diagnostic review threshold.; score=0.131

### scene3_L067 — aligned

- Words: 2; crop margins: start=0.226 s, end=0 s
- **LOW_ALIGNMENT_SCORE** ("Don't", index 0): Word score is below the diagnostic review threshold.; score=0.328
- **CROP_EDGE_END**: The last aligned word is at or very near the end of the audio crop.; margin=0 s

### scene3_L068 — aligned

- Words: 13; crop margins: start=0.181 s, end=0.161 s
- **LOW_ALIGNMENT_SCORE** ("They're", index 0): Word score is below the diagnostic review threshold.; score=0.004
- **LOW_ALIGNMENT_SCORE** ("or", index 4): Word score is below the diagnostic review threshold.; score=0.322
- **LOW_ALIGNMENT_SCORE** ("at", index 7): Word score is below the diagnostic review threshold.; score=0.371

### scene3_L069 — aligned

- Words: 14; crop margins: start=0.302 s, end=0.121 s
- **LOW_ALIGNMENT_SCORE** ("At", index 0): Word score is below the diagnostic review threshold.; score=0.048
- **LOW_ALIGNMENT_SCORE** ("of", index 4): Word score is below the diagnostic review threshold.; score=0.02
- **LOW_ALIGNMENT_SCORE** ("them", index 5): Word score is below the diagnostic review threshold.; score=0.001
- **LOW_ALIGNMENT_SCORE** ("for", index 12): Word score is below the diagnostic review threshold.; score=0.13

### scene3_L070 — aligned

- Words: 9; crop margins: start=0.1819 s, end=0.4041 s
- **LOW_ALIGNMENT_SCORE** ("Well,", index 0): Word score is below the diagnostic review threshold.; score=0.271
- **LOW_ALIGNMENT_SCORE** ("if", index 1): Word score is below the diagnostic review threshold.; score=0.001
- **LOW_ALIGNMENT_SCORE** ("it", index 2): Word score is below the diagnostic review threshold.; score=0.008
- **LOW_ALIGNMENT_SCORE** ("to", index 4): Word score is below the diagnostic review threshold.; score=0.4
- **LOW_ALIGNMENT_SCORE** ("I'll", index 6): Word score is below the diagnostic review threshold.; score=0.142
- **LOW_ALIGNMENT_SCORE** ("it.", index 8): Word score is below the diagnostic review threshold.; score=0.436

### scene3_L071 — aligned

- Words: 19; crop margins: start=0.241 s, end=0.321 s
- **LOW_ALIGNMENT_SCORE** ("a", index 3): Word score is below the diagnostic review threshold.; score=0.277
- **LOW_ALIGNMENT_SCORE** ("and", index 6): Word score is below the diagnostic review threshold.; score=0.473
- **LOW_ALIGNMENT_SCORE** ("I'm", index 9): Word score is below the diagnostic review threshold.; score=0.164
- **LOW_ALIGNMENT_SCORE** ("going", index 10): Word score is below the diagnostic review threshold.; score=0.011
- **LOW_ALIGNMENT_SCORE** ("to", index 11): Word score is below the diagnostic review threshold.; score=0.01
- **LOW_ALIGNMENT_SCORE** ("need", index 12): Word score is below the diagnostic review threshold.; score=0.331

### scene3_L072 — aligned

- Words: 11; crop margins: start=0.403 s, end=0.141 s
- **LOW_ALIGNMENT_SCORE** ("where", index 3): Word score is below the diagnostic review threshold.; score=0.438
- **LOW_ALIGNMENT_SCORE** ("I", index 4): Word score is below the diagnostic review threshold.; score=0.479
- **LOW_ALIGNMENT_SCORE** ("them,", index 7): Word score is below the diagnostic review threshold.; score=0.456

### scene3_L074 — aligned

- Words: 8; crop margins: start=0.283 s, end=0.324 s
- **LOW_ALIGNMENT_SCORE** ("when", index 5): Word score is below the diagnostic review threshold.; score=0.303

### scene3_L075 — aligned

- Words: 25; crop margins: start=0.3009 s, end=0.4411 s
- **LOW_ALIGNMENT_SCORE** ("of", index 22): Word score is below the diagnostic review threshold.; score=0.096

### scene3_L076 — aligned

- Words: 13; crop margins: start=0.282 s, end=0.181 s
- **LOW_ALIGNMENT_SCORE** ("on", index 1): Word score is below the diagnostic review threshold.; score=0

### scene3_L079 — aligned

- Words: 6; crop margins: start=0.283 s, end=0.223 s
- **LOW_ALIGNMENT_SCORE** ("I", index 1): Word score is below the diagnostic review threshold.; score=0
- **LOW_ALIGNMENT_SCORE** ("my", index 3): Word score is below the diagnostic review threshold.; score=0.399

### scene3_L080 — aligned

- Words: 2; crop margins: start=0.268 s, end=0.165 s
- **LOW_ALIGNMENT_SCORE** ("And", index 0): Word score is below the diagnostic review threshold.; score=0.465
- **LOW_ALIGNMENT_SCORE** ("the", index 1): Word score is below the diagnostic review threshold.; score=0.327

### scene3_L084 — aligned

- Words: 6; crop margins: start=0.342 s, end=0.322 s
- **LOW_ALIGNMENT_SCORE** ("weren't", index 1): Word score is below the diagnostic review threshold.; score=0.119

### scene3_L086 — aligned

- Words: 6; crop margins: start=0.365 s, end=0.061 s
- **LOW_ALIGNMENT_SCORE** ("want", index 1): Word score is below the diagnostic review threshold.; score=0.111
- **LOW_ALIGNMENT_SCORE** ("to", index 2): Word score is below the diagnostic review threshold.; score=0.115
- **CROP_EDGE_END**: The last aligned word is at or very near the end of the audio crop.; margin=0.061 s

### scene3_L088 — aligned

- Words: 9; crop margins: start=0.262 s, end=0.141 s
- **LOW_ALIGNMENT_SCORE** ("It's", index 0): Word score is below the diagnostic review threshold.; score=0.004
- **LOW_ALIGNMENT_SCORE** ("we", index 5): Word score is below the diagnostic review threshold.; score=0.346

## Interpretation

This is a diagnostic report, not an automatic acceptance/rejection decision. Alignment scores are not calibrated probabilities, and no timestamps were modified.
