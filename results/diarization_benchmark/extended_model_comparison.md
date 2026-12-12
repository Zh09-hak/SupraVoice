# Extended model comparison — Audacity-verified 62 utterances

The reference contains 62 single-speaker utterances across nine characters. One shared utterance and nine event inventory rows are excluded. Scores use the same 20% maximum-overlap assignment rule. These are utterance-level identity metrics, not DER.

| System | Assigned | Coverage | B³ F1 | Pairwise F1 | End-to-end B³ F1 | End-to-end Pairwise F1 | Clusters |
|---|---:|---:|---:|---:|---:|---:|---:|
| NeMo_Offline_LOO_Consensus | 55/62 | 88.7% | 0.847 | 0.814 | 0.788 | 0.753 | 8 |
| NeMo_Offline | 47/62 | 75.8% | 0.821 | 0.758 | 0.685 | 0.606 | 8 |
| UMAP_Leaf | 51/62 | 82.3% | 0.790 | 0.738 | 0.669 | 0.581 | 15 |
| NeMo_Streaming | 51/62 | 82.3% | 0.742 | 0.630 | 0.665 | 0.543 | 7 |
| ERes2Net_VoxCeleb | 62/62 | 100.0% | 0.729 | 0.663 | 0.729 | 0.663 | 7 |
| CAM++_VoxCeleb | 62/62 | 100.0% | 0.725 | 0.677 | 0.725 | 0.677 | 9 |
| 3D_Speaker | 62/62 | 100.0% | 0.658 | 0.583 | 0.658 | 0.583 | 6 |
| ECAPA_Min1 | 62/62 | 100.0% | 0.658 | 0.583 | 0.658 | 0.583 | 6 |
| No_Merge | 62/62 | 100.0% | 0.658 | 0.583 | 0.658 | 0.583 | 6 |
| ECAPA | 60/62 | 96.8% | 0.651 | 0.618 | 0.647 | 0.602 | 6 |
| ECAPA_3D_Speaker | 62/62 | 100.0% | 0.647 | 0.512 | 0.647 | 0.512 | 7 |
| Pyannote | 62/62 | 100.0% | 0.525 | 0.391 | 0.525 | 0.391 | 6 |
| UMAP_HDBSCAN | 62/62 | 100.0% | 0.480 | 0.277 | 0.480 | 0.277 | 3 |
| ERes2Net_Short | 62/62 | 100.0% | 0.220 | 0.197 | 0.220 | 0.197 | 1 |

## Main observations

- NeMo V3 Offline is the best standalone conditional clusterer: B³ F1 0.821, Pairwise F1 0.758, but only 47/62 assignments.
- UMAP_Leaf has high conditional precision but over-fragments into 15 clusters and misses 11 references.
- ERes2Net VoxCeleb assigns all 62 and reaches B³ F1 0.729, Pairwise F1 0.663.
- CAM++ VoxCeleb assigns all 62, produces nine clusters, and has B³ F1 0.725, Pairwise F1 0.677; however 11 intervals are ambiguous.
- 3D_Speaker, ECAPA_Min1 and No_Merge outputs are byte-identical and are one unique hypothesis, not three independent results.
- ERes2Net_Short collapses the scene into one cluster and is unsuitable for multi-speaker identity.

## Leave-one-out consensus fallback

NeMo Offline remains primary. For each unassigned target utterance, the target itself is excluded while mapping source clusters to the Offline cluster space using other co-assigned rows. Mapping requires at least three calibration rows, support >=0.80 and margin >=0.50. A source contributes only with >=0.70 overlap, below 0.15 secondary-speaker overlap and no ambiguity. A fallback is accepted only with at least three distinct source-output votes for the same Offline cluster.

Accepted rows: GT045, GT051, GT052, GT053, GT054, GT055, GT057, GT062. Coverage rose from 47/62 to 55/62 (88.7%). Conditional B³ F1 is 0.847; Pairwise F1 is 0.814. End-to-end B³ F1 is 0.788; end-to-end Pairwise F1 is 0.753.

GT004 and GT056 remain unassigned despite two votes: in this scene, the two supporting systems would have mapped them to the wrong Offline cluster. GT013 and GT017 had only one supporting model each. Abstention is safer than forced assignment.

This is a single-scene diagnostic. Leave-one-out protects each target from contributing to its own mapping, but the rest of the same scene is still used. Model outputs are correlated. Validate on additional scenes with held-out mapping/calibration before production use.
