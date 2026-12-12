# Cluster composition against the manually reviewed reference

These are raw hypothesis-cluster counts, not semantic character assignments. Speaker labels are local to each model run and must not be compared literally across systems.

## ECAPA

| Hypothesis cluster | Reference-character composition |
|---|---|
| 0 | Sammy: 8; Giorgi: 3; Danny: 1 |
| 1 | Lincoln: 6; Danny: 2; Giorgi: 1; Ellis: 1 |
| 2 | Donovan: 7; Senator Blake: 3 |
| 3 | Father James: 9; Lincoln: 1 |
| 4 | Ellis: 2; Father James: 1 |
| 5 | Marcano: 10; Ellis: 2; Danny: 2; Giorgi: 1 |

## Pyannote

| Hypothesis cluster | Reference-character composition |
|---|---|
| SPEAKER_03 | Sammy: 4; Danny: 2; Marcano: 1 |
| SPEAKER_02 | Marcano: 8; Ellis: 5; Sammy: 5; Giorgi: 4; Lincoln: 2; Danny: 2 |
| SPEAKER_04 | Lincoln: 5; Danny: 2; Giorgi: 1; Marcano: 1 |
| SPEAKER_05 | Father James: 10; Donovan: 2 |
| SPEAKER_00 | Senator Blake: 2 |
| SPEAKER_01 | Donovan: 5; Senator Blake: 1 |

## NeMo Offline

| Hypothesis cluster | Reference-character composition |
|---|---|
| speaker_1 | Danny: 4 |
| speaker_2 | Sammy: 9; Lincoln: 1; Danny: 1 |
| speaker_3 | Ellis: 2; Lincoln: 1; Danny: 1 |
| speaker_4 | Marcano: 10; Giorgi: 3 |
| speaker_5 | Lincoln: 4 |
| speaker_6 | Father James: 5 |
| speaker_7 | Senator Blake: 3 |
| speaker_8 | Donovan: 3 |

## NeMo Streaming

| Hypothesis cluster | Reference-character composition |
|---|---|
| speaker_1 | Danny: 4 |
| speaker_2 | Sammy: 9; Ellis: 1; Lincoln: 1; Giorgi: 1 |
| speaker_4 | Marcano: 8; Ellis: 2; Giorgi: 2; Donovan: 2; Lincoln: 1; Danny: 1 |
| speaker_5 | Lincoln: 4 |
| speaker_6 | Father James: 9 |
| speaker_7 | Senator Blake: 3 |
| speaker_8 | Donovan: 3 |

## Notes

- ECAPA's two labels for Senator Blake and Donovan are identical across all assigned utterances, confirming their merger in this run.
- NeMo Offline's `speaker_4` mixes Giorgi and Marcano; its strong conditional score coexists with 15 unassigned reference utterances.
- NeMo Streaming has a larger assigned set, but some of its local clusters mix Marcano with other characters, including Giorgi and Donovan.
- Pyannote forms several broad mixed clusters and also has ten intervals with meaningful secondary-speaker overlap.


## CAM++ VoxCeleb

| Cluster | Reference-character composition |
|---|---|
| 0 | undefined: 10 |
| 1 | undefined: 4 |
| 2 | undefined: 7 |
| 3 | undefined: 11 |
| 4 | undefined: 5 |
| 5 | undefined: 3 |
| 6 | undefined: 13 |
| 7 | undefined: 4 |
| 8 | undefined: 5 |


## ERes2Net VoxCeleb

| Cluster | Reference-character composition |
|---|---|
| 0 | undefined: 16 |
| 1 | undefined: 9 |
| 2 | undefined: 11 |
| 3 | undefined: 13 |
| 4 | undefined: 3 |
| 5 | undefined: 3 |
| 6 | undefined: 7 |


## ECAPA 3D Speaker

| Cluster | Reference-character composition |
|---|---|
| 0 | undefined: 10 |
| 1 | undefined: 6 |
| 2 | undefined: 24 |
| 3 | undefined: 2 |
| 4 | undefined: 7 |
| 5 | undefined: 9 |
| 6 | undefined: 4 |


## 3D Speaker

| Cluster | Reference-character composition |
|---|---|
| 0 | undefined: 10 |
| 1 | undefined: 5 |
| 2 | undefined: 11 |
| 3 | undefined: 20 |
| 4 | undefined: 9 |
| 5 | undefined: 7 |


## UMAP Leaf

| Cluster | Reference-character composition |
|---|---|
| 0 | undefined: 6 |
| 1 | undefined: 3 |
| 2 | undefined: 2 |
| 3 | undefined: 2 |
| 4 | undefined: 9 |
| 5 | undefined: 1 |
| 6 | undefined: 2 |
| 7 | undefined: 6 |
| 8 | undefined: 1 |
| 9 | undefined: 2 |
| 10 | undefined: 2 |
| 11 | undefined: 3 |
| 12 | undefined: 7 |
| 13 | undefined: 1 |
| 14 | undefined: 4 |


## LOO consensus abstention control

The eight accepted fallbacks are GT045, GT051, GT052, GT053, GT054, GT055, GT057, GT062. GT004 and GT056 were rejected despite two votes because those mappings pointed to the wrong Offline cluster. GT013 and GT017 had only one valid source vote. This confirms that the strict three-source threshold is materially safer than a two-source rule on this sample.
