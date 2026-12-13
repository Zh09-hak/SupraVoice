# Second-scene validation — fmv_0620_a3_donovan_counterfeiter_0.wav

## Repository status (2026-12-13)

The original eight-channel file has been added to samples/fmv_0620_a3_donovan_counterfeiter_0.wav.

Verified repository blob metadata:
- Size: 63,585,436 bytes
- Duration: 82.793479 seconds
- Sample rate: 48 kHz
- Channels: 8
- Format: PCM 16-bit WAV

The committed inventory-level channel scan already contains eight rows for this exact file. These are signal-activity measurements, not speech-recognition or source-separation results:

| Channel | RMS (dBFS) | Peak (dBFS) | Fraction of samples above -40 dBFS |
|---:|---:|---:|---:|
| 1 | -42.948 | -9.628 | 0.021421 |
| 2 | -40.611 | -9.324 | 0.019011 |
| 3 | -26.109 | -2.342 | 0.494949 |
| 4 | -91.723 | -74.746 | 0.000000 |
| 5 | -45.719 | -12.121 | 0.014538 |
| 6 | -49.525 | -11.822 | 0.008854 |
| 7 | -45.904 | -13.503 | 0.013686 |
| 8 | -45.293 | -14.842 | 0.012496 |

Channel 3 is the strongest candidate for the first diarization pass. Channel 4 is effectively silent. This does not prove that channel 3 contains only dialogue; the other channels must remain preserved in the source file, and the selected channel is only a model input candidate.

## Run the two NeMo V3 presets

Use the same local environment that produced the first-scene NeMo RTTMs, with nemo-speech, ffmpeg and ffprobe available in PATH.

From the repository root, after git pull, run:

    powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_supravoice_second_scene_diarization.ps1

The runner:
1. verifies that the source is an eight-channel audio file;
2. selects channel 3 (one-based; FFmpeg channel c2) without modifying the original WAV;
3. extracts a temporary mono PCM16 / 48 kHz input;
4. runs nemotron-3-diarization on CPU using v3-offline and v3-streaming, sequentially;
5. saves the RTTM files, logs and run metadata;
6. deletes the temporary mono extraction after the runs.

Outputs are written under:

    results/nemotron_diarization/fmv_0620_counterfeiter/

Expected files:
- fmv_0620_a3_donovan_counterfeiter_v3_offline.rttm
- fmv_0620_a3_donovan_counterfeiter_v3_offline.log
- fmv_0620_a3_donovan_counterfeiter_v3_streaming.rttm
- fmv_0620_a3_donovan_counterfeiter_v3_streaming.log
- channel_extraction.log
- run_metadata.json

The runner records exit codes and local anonymous speaker IDs. Do not rename NeMo clusters to character names. Do not assume that the same speaker_1 label means the same person in the two presets or in another scene.

## What happens after inference

1. Inspect the RTTM output for missed speech, fragmented turns, overlaps, very short turns and number of local clusters.
2. Use the same ECAPA-TDNN VoxCeleb embedding model already used by the first-scene registry probe to build per-character enrollment prototypes from the manually verified first-scene speech.
3. Extract embeddings from clean, sufficiently long turns in each new-scene anonymous cluster. Compare each new cluster to the enrollment prototypes and report top candidates, similarity margins and anchor counts.
4. Treat those scores as candidate rankings, not identity probabilities. No automatic cross-scene merge is allowed from a single cosine threshold.
5. Export only a small set of side-by-side audio examples for human confirmation. The filename suggests Donovan may appear, but that is not evidence and must not affect inference or matching.

The second scene has no manually verified speaker transcript yet. Until a human confirms a same-speaker or different-speaker pair, the results are a cross-scene retrieval experiment, not a scored accuracy benchmark.
