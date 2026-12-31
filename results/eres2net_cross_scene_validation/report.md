# ERes2Net three-scene cross-scene validation

Status: completed
Model: 3dspeaker_speech_eres2net_sv_en_voxceleb_16k
Embedding dimension: 192
Minimum anchor duration: 1.50s

## Successful anchors

| Scene | Count |
|---|---:|
| scene1 | 35 |
| scene2 | 7 |
| scene3 | 56 |

Embedding failures: 0. See embedding_failures.csv.

## Pairwise cosine distributions

| Comparison | N | Mean | Median | Min | Max |
|---|---:|---:|---:|---:|---:|
| different_speaker_cross_scene | 2291 | 0.091015 | 0.089282 | -0.24039 | 0.508069 |
| different_speaker_same_scene | 1503 | 0.092932 | 0.086772 | -0.179762 | 0.491477 |
| same_speaker_cross_scene | 306 | 0.516168 | 0.528896 | 0.205124 | 0.753022 |
| same_speaker_same_scene | 653 | 0.583305 | 0.595073 | 0.079719 | 0.863552 |

## Scene-1 gallery against held-out scenes

- Gallery speakers: 8
- Gallery anchors: 35
- Held-out queries: 63
- Known-speaker queries: 48
- Known-speaker top-1 accuracy: 1.0
- Open-set unknown queries: 15
- Known top-score stats: {'count': 48, 'mean': 0.631814, 'median': 0.655077, 'std': 0.078564, 'min': 0.442735, 'max': 0.768626}
- Unknown top-score stats: {'count': 15, 'mean': 0.228294, 'median': 0.206398, 'std': 0.092532, 'min': 0.099398, 'max': 0.460079}

## Interpretation safeguards

- Embeddings are extracted from audio intervals only; labels are attached afterwards for scoring.
- Scene 1 is the gallery. Scene 2 and scene 3 are held-out query scenes.
- Scene 2 contains only owner-confirmed Donovan/Lincoln crops; its entire scene is not claimed to be fully annotated.
- Overlap, multi-speaker rows, non-speech events, and short utterances are excluded.
- The threshold sweep is exploratory and must not be copied into project.json.
- Pairwise comparisons are correlated within speakers/scenes; pair counts are not independent observations.
- No automatic identity assignment or Registry v2 update was performed.

The embeddings.npz file contains voice-derived biometric data and is intentionally ignored by Git. Do not commit it.
