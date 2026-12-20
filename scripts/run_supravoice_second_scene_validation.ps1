param(
    [string]$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$SpeakerLabRoot = "C:\SupraVoice_Benchmark\tools\3D-Speaker",
    [string]$FfmpegExe = "C:\ffmpeg\bin\ffmpeg.exe",
    [string]$FfprobeExe = "C:\ffmpeg\bin\ffprobe.exe",
    [int]$Threads = 4
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$source = Join-Path $RepoRoot "samples\fmv_0620_a3_donovan_counterfeiter_0.wav"
$probeScript = Join-Path $RepoRoot "scripts\supravoice_cross_scene_registry_probe.py"
$referenceGallery = Join-Path $RepoRoot "results\nemotron_diarization\scene_level\registry_probe\scene_speaker_registry_probe.embeddings.npz"
$outputDir = Join-Path $RepoRoot "results\cross_scene_validation\fmv_0620_a3_donovan_counterfeiter_0"

foreach ($requiredPath in @($source, $probeScript, $referenceGallery, $FfmpegExe, $FfprobeExe)) {
    if (-not (Test-Path -LiteralPath $requiredPath -PathType Leaf)) {
        throw "Required file not found: $requiredPath"
    }
}

foreach ($commandName in @("nemo-speech", "python")) {
    if (-not (Get-Command $commandName -ErrorAction SilentlyContinue)) {
        throw "Required command is not available in this PowerShell session: $commandName"
    }
}

if (-not (Test-Path -LiteralPath $SpeakerLabRoot -PathType Container)) {
    throw "3D-Speaker repository not found: $SpeakerLabRoot"
}
if ($Threads -lt 1) {
    throw "Threads must be >= 1."
}

New-Item -ItemType Directory -Force -Path $outputDir | Out-Null
$mono = Join-Path $outputDir "fmv_0620_channel03.wav"
$channelInfoPath = Join-Path $outputDir "channel03_stream_info.txt"

Write-Host "STEP 1: EXTRACT CHANNEL 3"
& $FfmpegExe -hide_banner -loglevel error -y -i $source -af "pan=mono|c0=c2" -c:a pcm_s16le $mono
$ffmpegCode = $LASTEXITCODE
if ($ffmpegCode -ne 0 -or -not (Test-Path -LiteralPath $mono -PathType Leaf)) {
    throw "FFmpeg failed to extract source channel 3. Exit code: $ffmpegCode"
}

$streamInfo = & $FfprobeExe -v error -show_entries stream=codec_name,sample_rate,channels -of default=noprint_wrappers=1 $mono
$ffprobeCode = $LASTEXITCODE
if ($ffprobeCode -ne 0) {
    throw "ffprobe failed. Exit code: $ffprobeCode"
}
$streamInfo | Set-Content -LiteralPath $channelInfoPath -Encoding UTF8
Write-Host ($streamInfo -join [Environment]::NewLine)
if (($streamInfo -join " ") -notmatch "channels=1") {
    throw "Channel extraction did not produce a mono WAV."
}

$rttmOffline = Join-Path $outputDir "fmv_0620_channel03_v3_offline.rttm"
$logOffline = Join-Path $outputDir "fmv_0620_channel03_v3_offline.log"
$rttmStreaming = Join-Path $outputDir "fmv_0620_channel03_v3_streaming.rttm"
$logStreaming = Join-Path $outputDir "fmv_0620_channel03_v3_streaming.log"

Write-Host "STEP 2A: NEMO V3 OFFLINE"
$ErrorActionPreference = "Continue"
nemo-speech diarize $mono --model nemotron-3-diarization --device cpu --preset v3-offline --format rttm --recording-id fmv_0620_channel03_v3_offline --output $rttmOffline *> $logOffline
$offlineCode = $LASTEXITCODE
$ErrorActionPreference = "Stop"

Write-Host "Offline exit code: $offlineCode"
Get-Content -LiteralPath $logOffline -Tail 30
if ($offlineCode -ne 0 -or -not (Test-Path -LiteralPath $rttmOffline -PathType Leaf)) {
    throw "NeMo V3 Offline failed. Inspect $logOffline"
}

Write-Host "STEP 2B: NEMO V3 STREAMING"
$ErrorActionPreference = "Continue"
nemo-speech diarize $mono --model nemotron-3-diarization --device cpu --preset v3-streaming --format rttm --recording-id fmv_0620_channel03_v3_streaming --output $rttmStreaming *> $logStreaming
$streamingCode = $LASTEXITCODE
$ErrorActionPreference = "Stop"

Write-Host "Streaming exit code: $streamingCode"
Get-Content -LiteralPath $logStreaming -Tail 30
if ($streamingCode -ne 0 -or -not (Test-Path -LiteralPath $rttmStreaming -PathType Leaf)) {
    throw "NeMo V3 Streaming failed. Inspect $logStreaming"
}

$offlineProbeDir = Join-Path $outputDir "offline_registry_probe"
$streamingProbeDir = Join-Path $outputDir "streaming_registry_probe"

Write-Host "STEP 3A: OFFLINE CROSS-SCENE PROBE"
& python $probeScript --wav $mono --rttm $rttmOffline --reference-prototypes-npz $referenceGallery --output-dir $offlineProbeDir --speakerlab-root $SpeakerLabRoot --threads $Threads
$offlineProbeCode = $LASTEXITCODE
if ($offlineProbeCode -ne 0) {
    throw "Offline cross-scene probe failed. Exit code: $offlineProbeCode"
}

Write-Host "STEP 3B: STREAMING CROSS-SCENE PROBE"
& python $probeScript --wav $mono --rttm $rttmStreaming --reference-prototypes-npz $referenceGallery --output-dir $streamingProbeDir --speakerlab-root $SpeakerLabRoot --threads $Threads
$streamingProbeCode = $LASTEXITCODE
if ($streamingProbeCode -ne 0) {
    throw "Streaming cross-scene probe failed. Exit code: $streamingProbeCode"
}

$manifest = [ordered]@{
    experiment = "fmv_0620_cross_scene_registry_validation"
    source_audio = $source
    source_file_bytes = (Get-Item -LiteralPath $source).Length
    extracted_channel = 3
    extracted_channel_index_zero_based = 2
    extracted_mono_wav = $mono
    channel_stream_info = @($streamInfo)
    nemo_model = "nemotron-3-diarization"
    device = "cpu"
    presets = @("v3-offline", "v3-streaming")
    reference_gallery = $referenceGallery
    embedding_model = "iic/speech_ecapa-tdnn_sv_en_voxceleb_16k"
    embedding_model_revision = "v1.0.1"
    offline_rttm = $rttmOffline
    streaming_rttm = $rttmStreaming
    offline_probe_dir = $offlineProbeDir
    streaming_probe_dir = $streamingProbeDir
    automatic_identity_merges = $false
}
$manifestPath = Join-Path $outputDir "run_manifest.json"
$manifest | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $manifestPath -Encoding UTF8

Write-Host "COMPLETE"
Write-Host "Output directory: $outputDir"
Write-Host "Offline candidates: $offlineProbeDir\cross_scene_registry_probe.candidate_matches.csv"
Write-Host "Streaming candidates: $streamingProbeDir\cross_scene_registry_probe.candidate_matches.csv"
Write-Host "Run manifest: $manifestPath"
Write-Host "No automatic speaker identity merges were made."
