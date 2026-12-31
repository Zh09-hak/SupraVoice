# SupraVoice reference-review files

These files are derived from the manually typed transcript in `history_of_creating.txt` and the existing WhisperX word alignment. They are **candidate annotations**, not a completed ground truth.

## Files

- `fmv_0200_channel03_manual_transcript.csv` — all 62 speech records and nine event records copied from the manual transcript. Original character IDs and wording are preserved, including spelling as typed.
- `fmv_0200_channel03_reference_candidates.csv` — 62 speech records with candidate time bounds inferred by monotonic word-sequence matching against WhisperX.
- `fmv_0200_channel03_events.csv` — nine manual non-speech vocal/event records. Their actual times are intentionally blank because they are not present in word alignment.
- `fmv_0200_channel03_review_queue.csv` — 21 speech records that did not meet the automatic text-alignment threshold, the shared multi-speaker phrase, and all nine events.
- `fmv_0200_registry_cluster_labels_posthoc.csv` — post-hoc mapping of first-scene anonymous NeMo chunk clusters to manual character labels by temporal overlap. This is for interpretation/evaluation only and must not be used by inference.

## Important interpretation

1. `auto_matched` means the manual text aligned to WhisperX words with the configured token-coverage and mean word-score thresholds. It does **not** mean that a human has verified the timestamp or speaker identity.
2. `needs_review` means the automatic match is incomplete or weak. Do not force these records into the scored subset.
3. Rows with `reference_type= speech_overlap_multi_speaker` represent shared speech and must not be scored as a single-speaker utterance.
4. Event queue listen windows are contextual search windows between neighbouring dialogue lines. They are not the real event boundaries.
5. Keep this reference completely separate from inference. It may be used only after each system has produced its predictions.

## Export review audio

From the repository root, run:

```powershell
python scripts/supravoice_export_reference_review_clips.py
```

This uses the existing FFmpeg installation and creates one WAV per queue row under `results/reference_review_clips/`. To use different paths:

```powershell
python scripts/supravoice_export_reference_review_clips.py --audio "samples/fmv_0200_channel03_full.wav" --queue "reference/fmv_0200_channel03_review_queue.csv" --output "results/reference_review_clips"
```

Listen to each clip and edit the corresponding CSV row(s) with the verified `start`, `end`, and `alignment_status=manual_verified`. For shared laughter/speech, record the actual overlapping speakers and boundaries without collapsing them to one speaker. Do not set `manual_verified` unless you have checked the original audio.

## Run a provisional diarization benchmark

From the repository root:

```powershell
python scripts/supravoice_evaluate_diarization.py --prediction "ECAPA=results/ecapa_whisperx_speaker_count_test/fmv_0200_channel03_auto.audit.json" --prediction "Pyannote=results/large_v3_server_batch/pyannote_diarization.json" --prediction "NeMo_Offline=results/nemotron_diarization/full_scene/full_v3_offline.rttm" --prediction "NeMo_Streaming=results/nemotron_diarization/full_scene/full_v3_streaming.rttm"
```

The default filter is now `manual_verified`, because the project owner has reviewed the utterance text, character identities and approximate timing in Audacity. Use `--status auto_matched` only for a provisional run on unverified rows. The evaluator reports conditional and end-to-end B-cubed and pairwise scores, purity, coverage, speaker-count errors, ambiguous overlaps, and per-character confusion. It supports the ECAPA audit JSON, Pyannote diarization JSON, and RTTM files.

To explicitly restrict scoring to manually verified rows, run:

```powershell
python scripts/supravoice_evaluate_diarization.py --status manual_verified --prediction "ECAPA=results/ecapa_whisperx_speaker_count_test/fmv_0200_channel03_auto.audit.json" --prediction "Pyannote=results/large_v3_server_batch/pyannote_diarization.json" --prediction "NeMo_Offline=results/nemotron_diarization/full_scene/full_v3_offline.rttm" --prediction "NeMo_Streaming=results/nemotron_diarization/full_scene/full_v3_streaming.rttm" --output results/diarization_benchmark/verified_metrics.json
```

The script assigns a hypothesis label by maximum per-speaker union overlap inside each reference candidate interval. Shared-speaker speech is excluded from the single-speaker identity score. Candidate interval overlap ratios are shown for diagnosis only; they are **not DER** or verified speech-time coverage.


## Audacity review update

The project owner listened through the dialogue in Audacity, checked the character assignments, and reviewed the manually adjusted start/end values. The 63 speech rows in `fmv_0200_channel03_reference_candidates.csv` are now marked `manual_verified`. The stated remaining timing uncertainty is approximately 0.1–0.3 s; boundaries with larger discrepancies were adjusted during review. This is suitable to begin the utterance-level identity benchmark, but DER should still use an explicit timing collar and a separately documented overlap policy.

The added Marcano line at approximately 165.10–166.25 s is `Stupid fuckin' niggas'?`. It is now assigned a unique sequential ID and linked to WhisperX source segment 78 (the old row had copied segment 76 and its seven-token statistics from the previous utterance; those copied values were corrected). The long Sammy line now follows the manually confirmed wording `his changes everything`, as recorded in the latest manual transcript.

The speech review queue is empty after this manual pass. The separate events CSV is retained as an event inventory, but laughter/sneezing/kissing/shooting are not forced into precise time spans for this identity benchmark. Continuous/shared laughter will stay excluded from single-speaker utterance metrics unless a future event-specific task needs it.


The current verified pilot scores 62 single-speaker utterances covering all nine reference characters. One shared spoken phrase and the nine event inventory rows are excluded. See `results/diarization_benchmark/manual_verified_62_report.md` and `results/diarization_benchmark/pilot_metrics.json`. The review queue is now empty; the events CSV is retained as an inventory without forced timestamps.


## Extended model benchmark and fallback probe

The repository includes a full 62-utterance scorecard for the saved 3D-Speaker variants, per-utterance predictions, and a leave-one-out cross-model fallback probe. See `results/diarization_benchmark/extended_model_comparison.md`. The evaluator accepts the 3D-Speaker JSON format where segment keys map to objects with `start`, `stop` and `speaker` fields; noise label `-1` is treated as unassigned.

Run the fallback probe with `python scripts/supravoice_loo_consensus_fallback.py` from the repository root. This is a single-scene diagnostic, not production-validated.


## Verified cross-scene enrollment anchors

`verified_cross_scene_enrollment_anchors.csv` is a small owner-reviewed
evaluation manifest with 14 timestamped crops:

- 7 Donovan crops (3 from scene 1, 4 from scene 2).
- 5 Lincoln crops (2 from scene 1, 3 from scene 2).
- 2 Senator Blake crops from scene 1, used as different-speaker controls.

The labels are based on the owner's listening review and the existing
post-hoc scene-1 reference mapping. This manifest is **evaluation-only**:
do not load its character labels into the inference path, use it for automatic
production speaker assignment, or treat it as a general-purpose character
database. The first-scene Donovan samples are marked as broadcast-filtered.
The scene-2 Donovan crop that overlaps the radio voice is trimmed to start at
40.879 s. The mixed police-radio/Lincoln material is not enrolled.

Run from the repository root:

```powershell
python .\scripts\run_supravoice_verified_enrollment_validation.py --validate-only
python .\scripts\run_supravoice_verified_enrollment_validation.py
```

The experiment writes pairwise scores, scene-1 gallery rankings and a JSON
summary under
`results/cross_scene_validation/fmv_0620_a3_donovan_counterfeiter_0/verified_enrollment_validation/`.
The embedding NPZ stays local and is ignored by Git. This is a small closed-set
diagnostic, not open-set calibration or an identity probability.
