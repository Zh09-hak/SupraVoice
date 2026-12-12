# SupraVoice — Diarization Benchmark Protocol

**Status:** working benchmark specification  
**Scope:** Mafia III FMV reference clip `fmv_0200_channel03_full.wav`  
**Reference duration:** 573.7012 s (speech in the manually reviewed transcript ends at approximately 434.36 s)  
**Last checked repository:** `Zh09-hak/SupraVoice`, branch `main`  

This document is a persistent experiment/evaluation contract. It is not a claim that any current model has passed the benchmark.

---

## 1. Ground truth and leakage rules

The independent manual transcript is present in `history_of_creating.txt`. Its character IDs are:

| ID | Character |
|---:|---|
| 1 | Danny |
| 2 | Sammy |
| 3 | Lincoln |
| 4 | Giorgi |
| 5 | Marcano |
| 6 | Ellis |
| 7 | Father James |
| 8 | Senator Blake |
| 9 | Donovan |

The transcript was manually prepared by the project owner. It labels dialogue turns and some non-speech events, including shared laughter, sneezing, kissing, and shooting.

**Evaluation-only rule:** character IDs and the transcript must never be supplied to diarization, embedding extraction, clustering, speaker-count selection, or global-registry inference. They may be used only after inference to build a reference and score predictions.

The transcript does not provide exact start/end times. Use WhisperX word-level alignment only to create *candidate* timestamps for each manually labelled utterance. This does not make WhisperX a diarization ground truth. The alignment must be audited, and ambiguous text matches must be flagged rather than silently accepted.

The repository contains `scripts/supravoice_transcription_corrections.json` for ASR text corrections. The complete manually typed transcript remains preserved in `history_of_creating.txt` and is now also extracted into `reference/fmv_0200_channel03_manual_transcript.csv`. Timestamp candidates and separate event annotations are maintained in the adjacent reference CSV files.

### Reference artefact to create

Create `reference/fmv_0200_channel03_reference.csv` (or JSONL) with at least:

- `utterance_id` — stable ID, e.g. `GT0001`;
- `character_id` — 1–9, or a list for genuinely simultaneous vocalisations;
- `character_name`;
- `text_manual` — the manually reviewed text;
- `start`, `end` — candidate times from WhisperX alignment;
- `alignment_status` — `auto_matched`, `needs_review`, `manual_verified`, `unmatched`;
- `event_type` — `speech`, `laughter`, `vocalisation`, `sound_event`, `unknown`;
- `overlap_group` — shared ID for genuinely overlapping reference turns;
- `notes`.

Do not ask the project owner to guess every duration by eye. Generate candidate times from the existing WhisperX alignment, then request human review only for low-confidence matches, overlaps, and boundary outliers.

---

## 2. Metric suite — always report the same set

### Primary: utterance/cluster identity quality

1. **B-cubed Precision / Recall / F1** — primary clustering metric. For each reference utterance, compare the intersection of its predicted cluster and reference character cluster. B-cubed precision penalises merging different characters; B-cubed recall penalises splitting one character across multiple predicted IDs.
2. **Pairwise Precision / Recall / F1** — evaluates whether pairs of reference utterances from the same character are assigned together, and whether different characters are kept apart.
3. **Cluster Purity** — fraction of items in predicted clusters that belong to each cluster's majority reference character. Report with inverse purity/completeness, because purity alone rewards over-splitting.
4. **Speaker Count Error** — absolute difference between predicted global speaker count and the number of reference characters actually present in the scored scope. Report both raw count and absolute error.
5. **Per-character recall and fragmentation** — for each character: utterances/duration assigned, most common predicted cluster, number of predicted clusters receiving that character, and any dominant cross-character merges.

### Coverage and abstention — never hide unassigned turns

Report separately:

- **Utterance coverage:** reference utterances receiving a speaker assignment / all eligible reference speech utterances.
- **Duration coverage:** reference speech duration assigned / total eligible reference speech duration.
- **Speech detection coverage:** fraction of reference speech time overlapped by any hypothesis speaker segment.
- **Attribution coverage:** fraction of reference speech time with an actual speaker ID rather than `null`/unassigned.

Always show two clustering score views:

- **Conditional scores:** among reference utterances that received a predicted speaker ID. These describe clustering quality conditional on making an assignment.
- **End-to-end scores:** retain unassigned utterances as unassigned singletons for clustering metrics and show coverage alongside them. Do not silently drop null predictions.

Exclude non-speech sound effects from speaker-identity metrics. Laughter can be included only when the reference explicitly identifies the laughing speaker(s); shared laughter should be handled as overlap/multi-label, not forced into one character.

### Later: time-based diarization quality

6. **DER (Diarization Error Rate)** — calculate only after reference start/end boundaries and overlap annotations have been manually checked. DER = (missed speech + false alarm speech + speaker confusion) / reference speaker time. State the collar and overlap-scoring policy in every report. Do not call WhisperX-generated timestamps independent ground truth.

### Separate global speaker-verification / stitching metrics

Cosine similarity between local prototypes is **not** a diarization score and is not an identity probability. For the Global Speaker Registry, create labelled same-speaker / different-speaker pairs from the manual reference and report:

- same/different pair ROC-AUC and EER when sufficient labelled pairs exist;
- false-merge rate and false-split rate at the selected operating threshold;
- top-1 match accuracy and top-1/top-2 margin;
- number of clusters with no reliable anchor and the percentage of speech duration they represent.

Select thresholds on a calibration subset and report final scores on held-out utterances/scenes. Do not choose a threshold by looking at the same examples used for the final reported score.

---

## 3. Historical baseline — preserve, but revalidate

The following numbers were reported in `history_of_creating.txt`. They are **legacy reported results**, not a fully reproducible benchmark yet: the per-utterance reference-to-hypothesis mapping and evaluator implementation are not currently committed as separate artefacts.

### ECAPA-TDNN + WhisperX aligned segments + Spectral clustering (`auto`, K=6)

- WhisperX aligned segments: 137 from 132 aligned records.
- ECAPA embeddings: 113 / 137; 24 short fragments remained unassigned.
- Reported embedding/segment coverage: 82.5% by count and 94.9% by duration (these are not the same denominator as the character-labelled score subset).
- Manual-text matching: 112 sufficiently matched reference items; three ambiguous text correspondences were excluded from that matching step.
- 100 of the 112 matched items received a speaker ID.
- Reported on the 100 assigned items: B-cubed P=65.5%, R=84.0%, F1=73.6%; Pairwise P=65.6%, R=88.1%, F1=75.2%; Purity=77%; inverse purity=88%.
- Historical diagnosis: speaker merging was the larger problem (precision lower than recall), with additional fragmentation. Senator Blake and Donovan were merged into the same predicted cluster in that run.

**Important:** the reported B-cubed/Pairwise values were calculated on the assigned subset. They must not be compared with a future score that includes unassigned turns unless the scoring protocol and denominator are made identical. Recompute them from a committed reference file and evaluator before using them as a formal baseline.

### ECAPA `auto` vs `oracle9` diagnostic

- Same 113 embeddings; `auto` generated 6 clusters, `oracle9` generated 9.
- After optimal cluster-label permutation, 95/113 embeddings retained the corresponding grouping (84.1%); 18 changed groups.
- Reported Adjusted Rand Index: 0.865.

This measures agreement/stability between two clusterings, **not** correctness against the nine-character reference. `oracle9` is diagnostic only and must never be used as the production speaker-count setting.

### ECAPA speech-only anchor experiment

- 132 reassembled utterances: 124 classified as speech and 8 as events excluded from speaker modelling.
- 41 long anchors; 50 short candidates; 33 speech utterances below the 0.75 s candidate minimum.
- 5 anchor clusters; 17/50 short candidates assigned; 33 abstained.
- Thresholds (cosine 0.55, margin 0.1415) came from internal leave-one-out calibration, not validated speaker-recognition accuracy.
- This experiment was not scored against the manual reference using the full metric suite.

### NeMo Nemotron 3 full-file runs

Based on the committed RTTM files:

| Run | Turns | Speaker IDs | Sum of turn durations | Union of covered timeline |
|---|---:|---:|---:|---:|
| V3 Offline | 73 | 8 | 147.054 s | 146.484 s |
| V3 Streaming | 86 | 8 | 161.368 s | 159.852 s |

The union is smaller than the sum when turns overlap. Turn counts and total seconds are activity summaries, not identity accuracy metrics. The model's 8-speaker cap also means its local output cannot be treated as a complete nine-character global registry.

### NeMo scene-level V3 Streaming + ECAPA registry probe

- Four local chunks with offsets 0, 170, 240, and 330 seconds.
- 84 RTTM turns and 11 local cluster keys; 10 clusters had ECAPA prototypes.
- 42 anchor embeddings extracted; one cluster (`part04/speaker_2`) had no prototype.
- Highest prototype similarities: `part02/speaker_1` ↔ `part03/speaker_1` = 0.8271; `part02/speaker_1` ↔ `part04/speaker_1` = 0.7409; `part03/speaker_1` ↔ `part04/speaker_1` = 0.6169.
- `part02/speaker_1` and `part03/speaker_1` directly cover the same original audio from 240.000–242.259 s. This is direct chunk-stitching evidence if that overlapped region contains one speaker.
- One-anchor clusters can report within-cluster cosine=1.0 trivially. This is not evidence of reliable cluster cohesion.
- Prototype cosine values are diagnostic rankings only. Do not automatically merge on a single global threshold.

---

## 4. Fair comparison rules

1. Score every candidate on the **same reference utterance IDs** and same reference scope. Do not compare different segment inventories as if the denominator were identical.
2. Keep separate rows for each engine/configuration: Pyannote Community-1; 3D-Speaker variants; ECAPA auto; ECAPA K=9 diagnostic; ECAPA speech-only anchors; NeMo full V3 Offline; NeMo full V3 Streaming; NeMo scene-level plus registry stitching.
3. Preserve the exact inference config, model/revision, segmentation source, thresholds, speaker-count mode, output path, and commit/hash for every run.
4. Cluster IDs are arbitrary per run. Before comparing two hypothesis outputs, align IDs with an optimal permutation (Hungarian matching) or use permutation-invariant metrics such as ARI. Never compare `speaker_2` labels literally across separate runs.
5. For RTTM-based systems, assign predictions to each reference speech interval by temporal overlap. Keep the full overlap distribution, not only the majority label. Mark a reference utterance as ambiguous when more than one hypothesis speaker significantly overlaps it.
6. Do not count the same original audio twice when combining overlapping scene chunks. Convert all times to the original timeline, deduplicate repeated speech regions, and use overlaps primarily as identity-stitching evidence.
7. Use independent manual labels only after inference. If tuning thresholds or model parameters against this clip, designate a separate held-out subset and do not present the tuned subset as an unbiased final test.

---

## 5. Immediate next steps — reference review before model tuning

1. Review the 21 speech rows in `reference/fmv_0200_channel03_review_queue.csv` and correct any text/time mismatches. A row is eligible for final scoring only after the original audio has been checked and its status is set to `manual_verified`.
2. Review the nine event windows separately. Add their verified boundaries to `reference/fmv_0200_channel03_events.csv`; shared laughter and the shared French phrase remain multi-speaker events, not single-speaker utterances.
3. Run `scripts/supravoice_evaluate_diarization.py` on the `auto_matched` subset for a provisional diagnostic, then rerun with `--status manual_verified` once reviewed.
4. Recompute the legacy ECAPA K=6 baseline on the exact same manually verified reference rows and same scoring rules before treating the historical values as reproduced.
5. Only after the reference is stable, evaluate the remaining 3D-Speaker and scene-level registry candidates using the same evaluator. Keep the global-speaker stitching test separate from utterance diarization metrics.

---

## 6. Project-owner review requests

No need to retype the manual transcript; it is recoverable from `history_of_creating.txt`. When a review is needed, provide a short list with exact original timestamps, candidate text/character, and the specific question (e.g. "same voice or two overlapping voices?"). Confirm only the flagged items and mark them `manual_verified`.

The original source WAV and excluded environment/model folders are not present in Git. Audio listening or waveform-level verification must therefore be done by the project owner locally, using those exact timestamp windows.

---

## 7. Repository status at the time of writing

- The benchmark protocol, experiment ledger, verbatim manual transcript CSV, timestamp-candidate reference, event list, and review queue are now committed.
- The reference now contains 63 manually reviewed speech records: 62 single-speaker utterances and one shared multi-speaker phrase, plus a separate inventory of nine non-speech/event rows. All 63 speech rows are marked `manual_verified`.
- `scripts/supravoice_evaluate_diarization.py` provides a reusable provisional evaluator for ECAPA audit JSON, Pyannote JSON, and RTTM; `scripts/supravoice_export_reference_review_clips.py` exports the audio review queue.
- The full-file NeMo V3 Streaming RTTM currently contains 86 turns; the scene-level four-part output remains 84 rows including the duplicated overlap across chunks.
- Latest registry-probe outputs are in `results/nemotron_diarization/scene_level/registry_probe/`.
- `.gitignore` currently contains `.venv`, `models`, `samples`, `src`, and `venvs`.

This file is a draft for the project owner to commit into the repository. No repository files were modified while preparing it.


## 8. Initial provisional pilot — 41 text-aligned utterances (historical; superseded)

A first diagnostic pass was run after extracting the complete manual transcript. It includes 41 single-speaker utterances with `alignment_status=auto_matched`, spanning all nine character IDs. Shared speech and the 21 uncertain utterances are excluded. Candidate timestamps have **not** yet been verified by listening, so the following values are provisional and must not be presented as final benchmark performance.

| System | Assigned | Utterance coverage | Conditional B³ F1 | Conditional Pairwise F1 | Predicted clusters | Ambiguous utterances |
|---|---:|---:|---:|---:|---:|---:|
| ECAPA + WhisperX | 39/41 | 95.1% | 0.7385 | 0.6887 | 6 | 0 |
| Pyannote Community-1 | 41/41 | 100.0% | 0.5822 | 0.4014 | 6 | 7 |
| NeMo V3 Offline | 32/41 | 78.0% | 0.9034 | 0.8593 | 8 | 0 |
| NeMo V3 Streaming | 33/41 | 80.5% | 0.8110 | 0.7123 | 7 | 2 |

The conditional scores use only utterances with a predicted speaker. The evaluator also reports end-to-end scores with each unassigned utterance treated as its own singleton, so abstentions are not hidden. These results suggest that NeMo Offline separates the assigned subset more cleanly, but it misses more utterances and does not assign a speaker to either eligible Giorgi utterance in this subset. This is a hypothesis for further testing, not a model selection decision.

The evaluated subset is a different unit and denominator from the legacy 100-item ECAPA baseline; do not compare the F1 values as a controlled before/after change. Candidate-interval overlap ratios include pauses between words and are explicitly not DER or true speech-time coverage. The full JSON diagnostic is `results/diarization_benchmark/pilot_metrics.json`.

### Initial review batch — completed

The previous review queue contained 21 uncertain speech records and nine event-context windows. The project owner subsequently reviewed the dialogue in Audacity and manually adjusted the reference. All 63 speech rows are now marked `manual_verified`, and the speech review queue has been cleared. Event timestamps remain intentionally unassigned; ongoing and shared laughter is not forced into short single-speaker events.


## 9. Audacity-reviewed benchmark — 62 single-speaker utterances

The project owner reviewed the dialogue text, speaker assignments and approximate utterance boundaries in Audacity. All 63 speech rows in the reference file are marked `manual_verified`; this includes 62 single-speaker utterances and one multi-speaker spoken phrase. Nine event inventory rows are kept separately and excluded from single-speaker identity metrics. The owner estimates remaining boundary uncertainty at approximately 0.1–0.3 seconds after correcting larger discrepancies. This is a manually reviewed reference for utterance-level identity evaluation; it is not yet a certified DER reference.

| System | Assigned | Coverage | B³ P | B³ R | B³ F1 | Pairwise F1 | Clusters | Count error | Ambiguous |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ECAPA | 60/62 | 96.8% | 0.555 | 0.788 | 0.651 | 0.618 | 6 | 3 | 1 |
| Pyannote | 62/62 | 100.0% | 0.431 | 0.669 | 0.525 | 0.391 | 6 | 3 | 10 |
| NeMo V3 Offline | 47/62 | 75.8% | 0.775 | 0.872 | 0.821 | 0.758 | 8 | 1 | 1 |
| NeMo V3 Streaming | 51/62 | 82.3% | 0.684 | 0.810 | 0.742 | 0.630 | 7 | 2 | 3 |

End-to-end B³ F1 when each unassigned reference utterance is retained as an unassigned singleton: ECAPA=0.647; Pyannote=0.525; NeMo_V3_Offline=0.685; NeMo_V3_Streaming=0.665. End-to-end Pairwise F1: ECAPA=0.602; Pyannote=0.391; NeMo_V3_Offline=0.606; NeMo_V3_Streaming=0.543.

**Interpretation:** NeMo V3 Offline has the strongest conditional clustering score (B³ F1 0.821, Pairwise F1 0.758), but assigns only 47/62 utterances. NeMo V3 Streaming assigns 51/62 with lower conditional B³ F1 (0.742). ECAPA assigns 60/62 but forms six clusters for nine reference identities. Pyannote assigns all utterances but has the weakest pairwise F1 (0.391). No production model is selected yet.

These scores are based on the manually reviewed utterance intervals and a max-overlap assignment rule (minimum 20% of the reference interval). Candidate interval overlap diagnostics are not DER. DER still requires an explicit collar, exact overlap handling, and separate treatment of shared laughter. The complete JSON is `results/diarization_benchmark/pilot_metrics.json`; the first 41-utterance unverified pilot is preserved as `pilot_metrics_auto_matched_41.json`.

The old 30-row review queue has been cleared after the manual dialogue pass. Continuous/shared laughter was deliberately not forced into discrete timestamps; the event inventory remains separate and out of scope for this speaker-identity benchmark.


## 10. Exploratory cross-model consensus fallback

A diagnostic maps ECAPA and NeMo V3 Streaming clusters to NeMo V3 Offline clusters using co-assigned utterances only. It fills an Offline abstention only when both sources map to the same Offline cluster, each source-cluster mapping has at least 90% support, and neither source marks the utterance ambiguous. On this scene it accepts four additional Father James utterances, increasing coverage from 47/62 to 51/62; conditional B³ F1 rises from 0.821 to 0.835 and Pairwise F1 from 0.758 to 0.794. This is an exploratory one-scene result, not a production claim. More scenes and held-out mapping/calibration are required.


## 11. Extended model comparison and leave-one-out fallback

The full saved 3D-Speaker result set has now been scored against the same 62 manually verified single-speaker utterances. The strongest standalone model remains NeMo V3 Offline (B³ F1 0.821, Pairwise F1 0.758, 47/62 assigned). ERes2Net VoxCeleb reaches full coverage with B³ F1 0.729 and Pairwise F1 0.663. CAM++ VoxCeleb reaches full coverage and exactly nine clusters (B³ F1 0.725, Pairwise F1 0.677) but has 11 ambiguous reference intervals. UMAP_Leaf reaches B³ F1 0.790 on its 51 assigned references but forms 15 clusters, indicating over-fragmentation. The 3D_Speaker, ECAPA_Min1 and No_Merge outputs are identical exports and are not separate independent results.

A leave-one-out multi-model consensus fallback experiment retains NeMo Offline as primary. For each target abstention, target row is omitted from source-cluster-to-NeMo mapping; mapping requires at least 3 co-assigned calibration rows, top share >=0.80 and margin >=0.50. Source evidence also requires >=0.70 target interval overlap, <0.15 second-speaker overlap, and no ambiguity. At least three distinct source outputs must agree on the same Offline cluster.

It accepted eight additional rows (GT045, GT051, GT052, GT053, GT054, GT055, GT057, GT062), increasing coverage from 47/62 to 55/62 (88.7%). Conditional B³ F1=0.8473, Pairwise F1=0.8135; end-to-end B³ F1=0.7879, Pairwise F1=0.7530. Two-vote cases GT004 and GT056 were deliberately rejected because their mappings pointed to the wrong Offline cluster.

This remains a single-scene exploratory result: the target is excluded from its own mapping, but the remainder of the scene is used and model outputs can be correlated. Validate on another scene with held-out mapping/calibration before production selection. Reproduce the fallback with `python scripts/supravoice_loo_consensus_fallback.py` after pulling the updated matrix.
