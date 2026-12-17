# Next-scene validation plan — SupraVoice Speaker Registry

## Confirmed repository input

The second source file is now committed in samples/:

- fmv_0620_a3_donovan_counterfeiter_0.wav
- 82.793479 seconds, 48 kHz, 8 channels, PCM 16-bit
- 63,585,436 bytes

The archive-wide channel scan already contains per-channel statistics for this exact recording. Channel 3 is the clear first candidate for dialogue analysis:

| Channel | RMS dBFS | Samples above -40 dBFS |
|---:|---:|---:|
| 1 | -42.948 | 2.1421% |
| 2 | -40.611 | 1.9011% |
| **3** | **-26.109** | **49.4949%** |
| 4 | -91.723 | 0% |
| 5 | -45.719 | 1.4538% |
| 6 | -49.525 | 0.8854% |
| 7 | -45.904 | 1.3686% |
| 8 | -45.293 | 1.2496% |

These are level/activity measurements, not proof that channel 3 contains clean dialogue. They do, however, make channel 3 the strongest first candidate. Channel 4 is effectively silent. Do not average all eight channels: that can mix unrelated tracks or introduce phase cancellation.

## First-scene reference gallery

The existing file results/nemotron_diarization/scene_level/registry_probe/scene_speaker_registry_probe.embeddings.npz contains 10 anonymous ECAPA cluster prototypes from the first-scene NeMo chunk analysis. Its summary reports 11 local clusters, 10 with usable prototypes, 42 anchor-turn embeddings and 35 cross-part similarity pairs. The prototypes are anonymous chunk-scoped clusters, not character names.

The separate file `reference/fmv_0200_registry_cluster_labels_posthoc.csv` maps first-scene chunk-local clusters to the manually verified character reference using temporal overlap. It is strictly **post-hoc interpretation/evaluation metadata** and must never be loaded by the inference or embedding-matching path.

## Run the complete second-scene probe

From the repository root, first pull the latest scripts:

    git pull

Activate the same Python environment that was used for the first-scene NeMo and 3D-Speaker runs. Then execute:

    powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_supravoice_second_scene_validation.ps1

The runner:
1. Extracts the third channel (zero-based index 2) into a new mono PCM WAV without changing the original eight-channel source.
2. Checks that the extracted file is mono.
3. Runs NeMo V3 Offline and V3 Streaming on the same channel-3 WAV.
4. Extracts ECAPA-TDNN embeddings from eligible RTTM turns using model revision v1.0.1.
5. Compares anonymous second-scene cluster prototypes with the first-scene prototype gallery.
6. Writes a run manifest and keeps RTTM, logs, embeddings, ranked candidates and detailed turn records.

The runner expects ffmpeg, ffprobe, nemo-speech, Python, and the existing 3D-Speaker checkout at C:\SupraVoice_Benchmark\tools\3D-Speaker to be available in the active PowerShell session.

## Main outputs to inspect

For each preset, the probe creates:

- cross_scene_registry_probe.summary.json
- cross_scene_registry_probe.candidate_matches.csv
- cross_scene_registry_probe.pairwise_similarity.csv
- cross_scene_registry_probe.embeddings.npz
- cross_scene_registry_probe.turns.json

The candidate CSV reports the best and runner-up first-scene anonymous clusters for every second-scene cluster, their cosine scores and the top-vs-runner-up margin.

## Interpretation and safeguards

- The manually verified character labels in the first-scene reference CSV are not loaded by this cross-scene matching path. The probe uses only anonymous first-scene cluster prototypes; character labels remain reserved for post-hoc evaluation and independent confirmation.
- The first-scene prototypes are anonymous. They must not be treated as character names without a separate verified mapping.
- Cosine similarity is a ranking score, not a calibrated probability.
- The script reports candidates but performs no automatic identity merge.
- Very short or overlapping speech turns are excluded as embedding anchors and remain visible in the turns report.
- Offline and Streaming agreement is useful supporting evidence, but the two presets are related systems, not fully independent biometric votes.
- A cross-scene link stays provisional until the candidate voices are independently confirmed. Only the few ranked candidate clips should need listening; the whole second scene does not need manual transcription.
- Final validation should include positive same-speaker pairs and negative different-speaker pairs, with false merges, false splits and abstentions reported separately.

## Targeted human listening after the first cross-scene run

The first run produced stable NeMo V3 clusters across the two presets. The candidate rankings are still provisional:
- scene2/speaker_2 ranks part03/speaker_3 first (cosine about 0.591–0.592; post-hoc reference mapping: Donovan), ahead of part03/speaker_2 (about 0.398; post-hoc reference mapping: Senator Blake).
- scene2/speaker_1 ranks two low-support Lincoln reference clusters first (about 0.592 and 0.489). Both first-scene reference prototypes have only one anchor each.
- scene2/speaker_3 has one 8.87-second turn that overlaps scene2/speaker_1 for about 2.94 seconds; it has no ECAPA prototype because the current anchor filter rejects overlapping turns.

No additional NeMo or ECAPA run is required before the listening review.

To export the selected A/B clips, from the repository root run:

    powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\export_supravoice_cross_scene_review_clips.ps1

The script exports 16 short WAVs and a review_queue.csv to:

    results/cross_scene_validation/fmv_0620_a3_donovan_counterfeiter_0/review_clips/

Listen to the Donovan-vs-Senator group first, then Lincoln candidate group, then overlap inspection. The queue contains exact source timestamps, questions, and blank human_verdict / human_notes columns. For each clip, fill human_verdict with same, different, uncertain, or not_speech, and add short comments in human_notes. Do not relabel scene2 clusters until listening has confirmed a candidate. The labels on first-scene clips are post-hoc reference labels only. The generated review WAVs are ignored by Git; do not push more derived game audio.

## Listening review results — completed (2026-12-13)

The owner filled all 16 verdicts in `review_queue.csv` (commit `ec63149`). Both main cross-scene hypotheses matched the independent listening check:

| Anonymous cluster | Verified identity | Human evidence |
|---|---|---|
| `scene2/speaker_2` | **Donovan — confirmed** | 4 scene-2 clips `same`; 3 scene-1 clips `same` with a note that they sound slightly different because of an old TV/radio effect |
| `scene2/speaker_1` | **Lincoln — confirmed** | 3 scene-2 clips `same`; both scene-1 reference clips `same` |
| `scene2/speaker_3` | radio police voice, mixed — **no identity** | `uncertain`: mostly unintelligible police radio, with Lincoln speaking the same words near the end |
| `part03/speaker_2` (scene 1) | Senator Blake — confirmed negative | both clips `different` vs Donovan |

The automated ranking agreed with the listening check: ECAPA placed Donovan (`part03/speaker_3`, cosine ≈0.592, margin ≈0.194) above Senator Blake (`part03/speaker_2`, ≈0.398) for `scene2/speaker_2`, and the low-support Lincoln prototype first for `scene2/speaker_1` (≈0.592, margin ≈0.102).

### Confirmed overlap case

The owner confirmed simultaneous speech in the overlap window. RTTM agreement between presets:

| Preset | `speaker_3` (radio) | `speaker_1` (Lincoln) | Overlap |
|---|---|---|---|
| V3 Offline | 32.001–40.879 | 36.231–39.169 | 2.938 s |
| V3 Streaming | 32.011–40.879 | 36.221–39.259 | 3.038 s |

NeMo detected two simultaneous speakers, and both presets produced nearly identical intervals. `scene2/speaker_3` must not be assigned a known identity or used as a clean ECAPA reference; it is preserved as a dedicated overlap-handling test case.

### Technical notes

- The filled CSV stores times with decimal commas (`15,031`) because `Export-Csv` used the owner's locale. The CSV is valid (quoted fields), but Python `float("15,031")` fails. The enrollment validator parses both separators; the exporter now writes invariant-culture decimals and refuses to overwrite a queue that already contains human verdicts (unless `-Force`).
- The 16 review WAVs stay local; only the CSV is tracked.

### Next stage

**Verified Enrollment Validation** — see `verified_enrollment_validation_plan.md`. Turn the confirmed Donovan/Lincoln clips into channel-aware enrollment sets, run an ECAPA-only same/different pair evaluation (91 labeled pairs), and prepare the ground for open-set `unknown` handling. No NeMo rerun is needed:

    powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_supravoice_verified_enrollment_validation.ps1

---

## Historical implementation note

The following describes the earlier branch-level enrollment experiment and is retained for provenance. For the authoritative merged validation runner, use `verified_enrollment_validation_plan.md` and `run_supravoice_verified_enrollment_validation.ps1` from the merged main line.

## Verified enrollment validation — next experiment

The owner completed the targeted listening queue. The evaluation manifest is
`reference/verified_cross_scene_enrollment_anchors.csv`:

- Donovan: three scene-1 broadcast-filtered anchors and four scene-2 anchors.
- Lincoln: two scene-1 anchors and three scene-2 anchors.
- Senator Blake: two scene-1 different-speaker controls, identified by the owner
  as Senator Blake rather than Donovan.
- The scene-2 Donovan crop originally starting at 40.491 s is trimmed to
  40.879 s to exclude the first 0.388 s overlapping the radio speaker.
- The mixed police-radio/Lincoln overlap is excluded from enrollment.

First validate the inputs from the repository root:

```powershell
python .\scripts\run_supravoice_verified_enrollment_validation.py --validate-only
```

Then run the ECAPA-only experiment in the same Python environment used by the
existing 3D-Speaker probe:

```powershell
python .\scripts\run_supravoice_verified_enrollment_validation.py
```

This reuses the existing ECAPA model and helper functions. It does not run
NeMo, alter source audio, perform source separation, fine-tune the model, or
merge identities. It extracts one embedding per verified crop, writes every
pairwise cosine score, and ranks each scene-2 anchor against scene-1 character
centroids.

Expected output directory:

`results/cross_scene_validation/fmv_0620_a3_donovan_counterfeiter_0/verified_enrollment_validation/`

Outputs:

- `verified_enrollment_anchors_embedded.csv` — crop provenance and embedding metadata.
- `verified_enrollment_pairwise.csv` — all same-speaker and different-speaker pairs.
- `verified_enrollment_cross_scene_ranking.csv` — scene-2 queries ranked against
  scene-1 character centroids.
- `verified_enrollment_summary.json` — grouped score distributions and ranking summary.
- `verified_enrollment_anchor_embeddings.npz` — local embeddings, intentionally
  Git-ignored.

Interpretation safeguards:

1. The anchor manifest is evaluation-only. Never load its character labels into
   production inference or automatic clustering.
2. Compare same-speaker cross-scene scores separately from same-scene scores.
   First-scene Donovan samples have broadcast filtering, unlike scene-2 samples.
3. The gallery ranking is a small closed-set test over Donovan, Lincoln and
   Senator Blake only. It does not test unknown-speaker rejection.
4. The 14 crops are limited and correlated. Report the individual scores and
   distributions; do not treat them as a representative accuracy benchmark.
5. Do not fine-tune ECAPA or select an open-set threshold yet. First inspect
   the score distributions and per-anchor rankings.
6. No NeMo Offline/Streaming rerun is required.