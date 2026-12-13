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
