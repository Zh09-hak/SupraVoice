# Exploratory consensus-fallback probe

## Idea

Use NeMo V3 Offline as the primary diarizer. Fill an Offline abstention only if ECAPA and NeMo V3 Streaming independently map the utterance to the same Offline cluster through one-to-one Hungarian alignment learned from co-assigned utterances. Require at least 90% support for both mappings and reject rows marked ambiguous by either source.

Character labels are not used to learn the cluster mapping. They are used only after the mapping is fixed to evaluate it.

## Outcome on this scene

- Primary NeMo Offline coverage: 47/62 (75.8%).
- Consensus hybrid coverage: 51/62 (82.3%).
- Accepted fallbacks: four utterances, all mapped to Offline `speaker_6`.
- The four accepted rows are Father James utterances; ECAPA cluster `3` maps to Offline `speaker_6` on 5/5 co-assigned rows, and Streaming cluster `speaker_6` maps to Offline `speaker_6` on 5/5 co-assigned rows.

| System | Assigned | Coverage | Conditional B³ F1 | Conditional Pairwise F1 | End-to-end B³ F1 | End-to-end Pairwise F1 |
|---|---:|---:|---:|---:|---:|---:|
| NeMo V3 Offline | 47/62 | 75.8% | 0.821 | 0.758 | 0.685 | 0.606 |
| NeMo Offline + consensus fallback | 51/62 | 82.3% | **0.835** | **0.794** | **0.740** | **0.697** |

The other four Offline abstentions are deliberately left unresolved because the secondary systems do not support a sufficiently strong common cluster mapping.

## Interpretation

This is a promising diagnostic, not a production result. It increases coverage by four utterances while improving the clustering scores on this one scene. However, the mapping and fallback rule were explored on the same scene used for evaluation. Test on additional scenes and hold out the mapping/calibration subset before treating the improvement as generalizable.

## Reproduce

Run the current probe artifacts from `results/diarization_benchmark/`. The per-utterance source labels and mapping support are preserved in `hybrid_consensus_probe.json`, `hybrid_consensus_fallbacks.csv`, and `hybrid_comparison.csv`.
