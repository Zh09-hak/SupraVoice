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

## First-scene reference gallery already available

results/nemotron_diarization/scene_level/registry_probe/scene_speaker_registry_probe.embeddings.npz

This contains 10 anonymous ECAPA cluster prototypes from the manually prepared first-scene NeMo chunk analysis. The companion summary reports 11 local clusters, 10 with usable prototypes, 42 anchor-turn embeddings and 35 cross-part similarity pairs. The prototypes are anonymous chunk-scoped clusters, not character names.

## Step 1 — extract the candidate dialogue channel

From the repository root in PowerShell:

    $root = (Get-Location).Path
    $source = Join-Path $root "samples\fmv_0620_a3_donovan_counterfeiter_0.wav"
    $outDir = Join-Path $root "results\cross_scene_validation\fmv_0620_a3_donovan_counterfeiter_0"
    New-Item -ItemType Directory -Force $outDir | Out-Null
    $mono = Join-Path $outDir "fmv_0620_channel03.wav"

    ffmpeg -hide_banner -loglevel error -y -i $source -af "pan=mono|c0=c2" -c:a pcm_s16le $mono
    if ($LASTEXITCODE -ne 0) { throw "FFmpeg failed while extracting channel 3." }

    ffprobe -v error -show_entries stream=codec_name,sample_rate,channels -of default=noprint_wrappers=1 $mono

Expected output: one mono stream at 48 kHz. The original eight-channel source remains untouched.

## Step 2 — run both established NeMo V3 presets

Run the offline and streaming tests separately on the extracted mono WAV. Preserve both RTTM and logs.

    $rttmOffline = Join-Path $outDir "fmv_0620_channel03_v3_offline.rttm"
    $logOffline = Join-Path $outDir "fmv_0620_channel03_v3_offline.log"

    nemo-speech diarize $mono --model nemotron-3-diarization --device cpu --preset v3-offline --format rttm --recording-id fmv_0620_channel03_v3_offline --output $rttmOffline *> $logOffline

    $offlineCode = $LASTEXITCODE
    Write-Host "Offline exit code: $offlineCode"
    Get-Content $logOffline -Tail 40

    if ($offlineCode -ne 0 -or -not (Test-Path $rttmOffline)) {
        throw "NeMo V3 Offline failed. Inspect the log before proceeding."
    }

    $rttmStreaming = Join-Path $outDir "fmv_0620_channel03_v3_streaming.rttm"
    $logStreaming = Join-Path $outDir "fmv_0620_channel03_v3_streaming.log"

    nemo-speech diarize $mono --model nemotron-3-diarization --device cpu --preset v3-streaming --format rttm --recording-id fmv_0620_channel03_v3_streaming --output $rttmStreaming *> $logStreaming

    $streamingCode = $LASTEXITCODE
    Write-Host "Streaming exit code: $streamingCode"
    Get-Content $logStreaming -Tail 40

    if ($streamingCode -ne 0 -or -not (Test-Path $rttmStreaming)) {
        throw "NeMo V3 Streaming failed. Inspect the log before proceeding."
    }

The pipeline uses the same CLI, model, CPU device and V3 presets as the first-scene experiments. Do not infer cross-scene identity from the raw NeMo speaker labels: those labels are local to each recording.

## Step 3 — compare second-scene clusters against the first-scene gallery

The new script, scripts/supravoice_cross_scene_registry_probe.py, extracts ECAPA-TDNN embeddings from second-scene RTTM turns and compares the resulting anonymous cluster prototypes with the saved first-scene gallery.

Run it once for each NeMo preset:

    $gallery = Join-Path $root "results\nemotron_diarization\scene_level\registry_probe\scene_speaker_registry_probe.embeddings.npz"
    $probe = Join-Path $root "scripts\supravoice_cross_scene_registry_probe.py"

    python $probe --wav $mono --rttm $rttmOffline --reference-prototypes-npz $gallery --output-dir (Join-Path $outDir "offline_registry_probe") --speakerlab-root "C:\SupraVoice_Benchmark\tools\3D-Speaker"
    if ($LASTEXITCODE -ne 0) { throw "Offline cross-scene probe failed." }

    python $probe --wav $mono --rttm $rttmStreaming --reference-prototypes-npz $gallery --output-dir (Join-Path $outDir "streaming_registry_probe") --speakerlab-root "C:\SupraVoice_Benchmark\tools\3D-Speaker"
    if ($LASTEXITCODE -ne 0) { throw "Streaming cross-scene probe failed." }

Each probe produces:

- cross_scene_registry_probe.summary.json
- cross_scene_registry_probe.candidate_matches.csv
- cross_scene_registry_probe.pairwise_similarity.csv
- cross_scene_registry_probe.embeddings.npz
- cross_scene_registry_probe.turns.json

## Interpretation and safeguards

- The first-scene prototypes are anonymous. They must not be treated as character names without a separate verified mapping.
- Cosine similarity is a ranking score, not a calibrated probability.
- The script reports the top and runner-up reference clusters and their margin. It performs no automatic identity merge.
- Very short or overlapping speech turns are excluded as embedding anchors and remain visible in the turns report.
- Offline and Streaming agreement is useful supporting evidence, but the two presets are related systems, not fully independent biometric votes.
- A cross-scene link stays provisional until the candidate audio is independently confirmed. The user should only need to listen to the few ranked candidate clips, not transcribe the whole second scene.
- Final validation should include positive same-speaker pairs and negative different-speaker pairs, with false merges, false splits and abstentions reported separately.
