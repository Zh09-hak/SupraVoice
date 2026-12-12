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
