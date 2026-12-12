# SupraVoice — manually verified diarization pilot

**Reference:** `reference/fmv_0200_channel03_reference_candidates.csv`  
**Scope:** `fmv_0200_channel03_full.wav`  
**Status:** manually reviewed in Audacity by the project owner  
**Scored set:** 62 single-speaker utterances, representing all 9 characters  
**Excluded:** 1 shared multi-speaker spoken phrase and 9 event inventory entries

## Results

| System | Assigned | Coverage | B³ P | B³ R | B³ F1 | Pairwise F1 | Clusters | Count error | Ambiguous |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ECAPA | 60/62 | 96.8% | 0.555 | 0.788 | **0.651** | 0.618 | 6 | 3 | 1 |
| Pyannote | 62/62 | 100.0% | 0.431 | 0.669 | **0.525** | 0.391 | 6 | 3 | 10 |
| NeMo V3 Offline | 47/62 | 75.8% | 0.775 | 0.872 | **0.821** | 0.758 | 8 | 1 | 1 |
| NeMo V3 Streaming | 51/62 | 82.3% | 0.684 | 0.810 | **0.742** | 0.630 | 7 | 2 | 3 |

## Abstention-aware scores

Unassigned reference utterances are retained as unique singleton predictions, so abstentions reduce end-to-end recall rather than disappearing from the score.

| System | End-to-end B³ F1 | End-to-end Pairwise F1 |
| ECAPA | 0.647 | 0.602 |
| Pyannote | 0.525 | 0.391 |
| NeMo V3 Offline | 0.685 | 0.606 |
| NeMo V3 Streaming | 0.665 | 0.543 |

## Interpretation

- **NeMo V3 Offline** has the strongest conditional clustering result: B³ F1 0.821, Pairwise F1 0.758. It assigns only 47/62 utterances, however, so its higher conditional quality comes with a meaningful abstention penalty.
- **NeMo V3 Streaming** assigns more dialogue (51/62) but has lower conditional B³ F1 (0.742).
- **ECAPA** assigns 60/62 utterances, but produces only six global clusters for nine reference identities, indicating merges.
- **Pyannote** assigns all 62 utterances but has the weakest pairwise score and 10 ambiguous intervals. Full coverage does not mean correct identity separation.

The current best next candidate is **NeMo V3 Offline**, but it should not be selected solely on these utterance-level scores. The missing assignments need to be inspected and a registry/continuity stage needs separate testing before choosing the production architecture.

## Reference and metric limitations

The owner reports an estimated residual utterance-boundary uncertainty of approximately 0.1–0.3 s after Audacity review, with larger discrepancies corrected. This is suitable to start speaker-identity benchmarking at utterance level. Do **not** interpret the interval-overlap diagnostics in the JSON as DER. A DER benchmark still needs a defined collar and overlap policy, particularly for overlapping dialogue and the continuous laughter in the scene.

The shared French phrase is marked multi-speaker and excluded from single-speaker clustering metrics. The separate events inventory is retained, but laughter/sneezing/kissing/shooting are not assigned fabricated durations. They are outside this benchmark.

## Reproducibility

Run from the repository root:

```powershell
python scripts/supravoice_evaluate_diarization.py --prediction "ECAPA=results/ecapa_whisperx_speaker_count_test/fmv_0200_channel03_auto.audit.json" --prediction "Pyannote=results/large_v3_server_batch/pyannote_diarization.json" --prediction "NeMo_Offline=results/nemotron_diarization/full_scene/full_v3_offline.rttm" --prediction "NeMo_Streaming=results/nemotron_diarization/full_scene/full_v3_streaming.rttm"
```

The evaluator now defaults to `--status manual_verified`. The complete machine-readable output is `results/diarization_benchmark/pilot_metrics.json`.


## Exploratory consensus fallback

A diagnostic aligned the anonymous clusters of ECAPA and NeMo V3 Streaming to NeMo V3 Offline using only utterances where both systems had assigned a speaker. A fallback was accepted only when both mapped the same NeMo Offline cluster with at least 90% support for each source cluster and neither source marked the utterance ambiguous.

This accepted four additional NeMo Offline abstentions (all four were Father James lines), increasing coverage from 47/62 (75.8%) to 51/62 (82.3%). Conditional B³ F1 changed from 0.821 to **0.835**, Pairwise F1 from 0.758 to **0.794**, end-to-end B³ F1 from 0.685 to **0.740**, and end-to-end Pairwise F1 from 0.606 to **0.697**.

This is explicitly an exploratory single-scene diagnostic. The mapping is learned from co-assigned predictions on the same scene, without character labels, but it must be tested on additional scenes and held-out mapping data before production use. Details are in `results/diarization_benchmark/hybrid_consensus_probe.json` and `results/diarization_benchmark/consensus_fallback_probe.md`.


## Extended model comparison — all saved 3D-Speaker variants

All saved 3D-Speaker outputs were evaluated on the same 62 Audacity-reviewed single-speaker utterances. Their labels and times were not used during inference. The 3D result JSONs have been converted to time intervals and scored with the same maximum-overlap rule as NeMo and Pyannote.

| System | Assigned | Coverage | B³ F1 | Pairwise F1 | End-to-end B³ F1 | End-to-end Pairwise F1 | Clusters |
|---|---:|---:|---:|---:|---:|---:|---:|
| ECAPA | 60/62 | 96.8% | 0.651 | 0.618 | 0.647 | 0.602 | 6 |
| Pyannote | 62/62 | 100.0% | 0.525 | 0.391 | 0.525 | 0.391 | 6 |
| NeMo_Offline | 47/62 | 75.8% | 0.821 | 0.758 | 0.685 | 0.606 | 8 |
| NeMo_Streaming | 51/62 | 82.3% | 0.742 | 0.630 | 0.665 | 0.543 | 7 |
| 3D_Speaker | 62/62 | 100.0% | 0.658 | 0.583 | 0.658 | 0.583 | 6 |
| CAM++_VoxCeleb | 62/62 | 100.0% | 0.725 | 0.677 | 0.725 | 0.677 | 9 |
| ECAPA_3D_Speaker | 62/62 | 100.0% | 0.647 | 0.512 | 0.647 | 0.512 | 7 |
| ERes2Net_Short | 62/62 | 100.0% | 0.220 | 0.197 | 0.220 | 0.197 | 1 |
| ERes2Net_VoxCeleb | 62/62 | 100.0% | 0.729 | 0.663 | 0.729 | 0.663 | 7 |
| ECAPA_Min1 | 62/62 | 100.0% | 0.658 | 0.583 | 0.658 | 0.583 | 6 |
| No_Merge | 62/62 | 100.0% | 0.658 | 0.583 | 0.658 | 0.583 | 6 |
| UMAP_HDBSCAN | 62/62 | 100.0% | 0.480 | 0.277 | 0.480 | 0.277 | 3 |
| UMAP_Leaf | 51/62 | 82.3% | 0.790 | 0.738 | 0.669 | 0.581 | 15 |

The `3D_Speaker`, `ECAPA_Min1`, and `No_Merge` result files have identical blob SHA and predictions; they are one unique output, not three independent variants. UMAP_Leaf's high conditional precision comes with 15 clusters and 51/62 coverage, suggesting fragmentation. ERes2Net VoxCeleb and CAM++ both cover all 62 rows; CAM++ has exactly nine clusters but 11 ambiguous intervals.

## Leave-one-out multi-model consensus — extended fallback

This supersedes the earlier exploratory two-source fallback section above. NeMo Offline remains the primary diarizer. For each missing target utterance, that target is excluded while matching source-model clusters to Offline clusters using other co-assigned utterances. We require at least three mapping rows, top mapping support >=0.80, margin >=0.50, target overlap >=0.70, second-speaker overlap <0.15, and no ambiguity flag. A fallback is only accepted with at least three distinct source-output votes for the same Offline cluster. Character labels are not involved in mapping or fallback selection.

Accepted additional assignments: **8** (GT045, GT051, GT052, GT053, GT054, GT055, GT057, GT062). Coverage rose from 47/62 (75.8%) to **55/62 (88.7%)**. Conditional B³ F1 is **0.847**, Pairwise F1 **0.814**. End-to-end B³ F1 is **0.788**, end-to-end Pairwise F1 **0.753**.

GT004 and GT056 were intentionally not filled: each had two votes, but both two-vote cases mapped to the wrong Offline cluster in this scene. GT013 and GT017 had only one valid vote each. This is evidence that a two-model agreement is not a sufficient fallback rule here.

**This is still a single-scene diagnostic**, not a production result. Leave-one-out excludes the target from its own mapping but uses the rest of the same scene. The models are correlated; different model names do not guarantee independent evidence. The next validation must use another scene and a held-out calibration/mapping subset.

Complete results: `results/diarization_benchmark/all_models_62_metrics.json`, `all_models_62_summary.csv`, `loo_consensus_metrics.json`, and `loo_consensus_fallbacks.csv`.
