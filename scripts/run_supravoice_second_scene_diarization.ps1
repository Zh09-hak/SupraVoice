[CmdletBinding()]
param(
    [string]$Source = "",
    [int]$Channel = 3,
    [string]$OutputDirectory = ""
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

$recordingId = "fmv_0620_a3_donovan_counterfeiter"
if ([string]::IsNullOrWhiteSpace($Source)) {
    $Source = Join-Path $repoRoot "samples\fmv_0620_a3_donovan_counterfeiter_0.wav"
}
if ([string]::IsNullOrWhiteSpace($OutputDirectory)) {
    $OutputDirectory = Join-Path $repoRoot "results\nemotron_diarization\fmv_0620_counterfeiter"
}

$sourcePath = (Resolve-Path -LiteralPath $Source).Path
$outputPath = [System.IO.Path]::GetFullPath($OutputDirectory)
New-Item -ItemType Directory -Force -Path $outputPath | Out-Null

$ffmpegCommand = Get-Command ffmpeg -ErrorAction Stop
$ffprobeCommand = Get-Command ffprobe -ErrorAction Stop
$nemoCommand = Get-Command nemo-speech -ErrorAction Stop
$ffmpegPath = $ffmpegCommand.Source
$ffprobePath = $ffprobeCommand.Source
$nemoPath = $nemoCommand.Source

if ($Channel -lt 1) {
    throw "--Channel is 1-based and must be >= 1."
}

$sourceProbeRaw = & $ffprobePath -v error -select_streams a:0 -show_entries stream=codec_name,sample_rate,channels,channel_layout,bits_per_sample -of json $sourcePath
if ($LASTEXITCODE -ne 0) {
    throw "ffprobe failed for source audio."
}
$sourceProbe = ($sourceProbeRaw -join [Environment]::NewLine) | ConvertFrom-Json
if (-not $sourceProbe.streams -or $sourceProbe.streams.Count -lt 1) {
    throw "No audio stream was found in the source WAV."
}
$sourceStream = $sourceProbe.streams[0]
if ([int]$sourceStream.channels -lt $Channel) {
    throw "Requested channel $Channel, but source contains only $($sourceStream.channels) channel(s)."
}
if ([int]$sourceStream.channels -ne 8) {
    throw "Expected the original 8-channel FMV WAV; found $($sourceStream.channels) channels. Review the source before continuing."
}

$sourceHash = (Get-FileHash -LiteralPath $sourcePath -Algorithm SHA256).Hash
$sourceSize = (Get-Item -LiteralPath $sourcePath).Length
$channelIndex = $Channel - 1
$panFilter = "pan=mono|c0=c$channelIndex"
$tempRoot = Join-Path $env:TEMP "SupraVoice\$recordingId"
New-Item -ItemType Directory -Force -Path $tempRoot | Out-Null
$monoWav = Join-Path $tempRoot ("channel_" + ("{0:D2}" -f $Channel) + ".wav")
$extractLog = Join-Path $outputPath "channel_extraction.log"

Write-Host "Source: $sourcePath"
Write-Host "Source channels: $($sourceStream.channels); sample rate: $($sourceStream.sample_rate)"
Write-Host "Extracting source channel $Channel (zero-based FFmpeg channel c$channelIndex)..."

try {
    & $ffmpegPath -hide_banner -nostdin -y -i $sourcePath -map 0:a:0 -af $panFilter -ac 1 -ar 48000 -c:a pcm_s16le $monoWav *> $extractLog
    $extractExitCode = $LASTEXITCODE
    if ($extractExitCode -ne 0 -or -not (Test-Path -LiteralPath $monoWav)) {
        Get-Content -LiteralPath $extractLog -Tail 40 -ErrorAction SilentlyContinue
        throw "FFmpeg channel extraction failed with exit code $extractExitCode."
    }

    $monoProbeRaw = & $ffprobePath -v error -select_streams a:0 -show_entries stream=codec_name,sample_rate,channels,channel_layout,bits_per_sample -of json $monoWav
    if ($LASTEXITCODE -ne 0) {
        throw "ffprobe failed for the extracted mono WAV."
    }
    $monoProbe = ($monoProbeRaw -join [Environment]::NewLine) | ConvertFrom-Json
    $monoStream = $monoProbe.streams[0]
    if ([int]$monoStream.channels -ne 1) {
        throw "Channel extraction did not produce mono audio."
    }

    function Invoke-NemoPreset {
        param(
            [string]$Preset,
            [string]$Suffix
        )

        $rttmName = $recordingId + "_" + $Suffix + ".rttm"
        $logName = $recordingId + "_" + $Suffix + ".log"
        $rttmPath = Join-Path $outputPath $rttmName
        $logPath = Join-Path $outputPath $logName
        if (Test-Path -LiteralPath $rttmPath) {
            Remove-Item -LiteralPath $rttmPath -Force
        }

        $runId = $recordingId + "_" + $Suffix
        $nemoArgs = @(
            "diarize",
            $monoWav,
            "--model", "nemotron-3-diarization",
            "--device", "cpu",
            "--preset", $Preset,
            "--format", "rttm",
            "--recording-id", $runId,
            "--output", $rttmPath
        )

        Write-Host "========== NeMo $Preset =========="
        & $nemoPath @nemoArgs *> $logPath
        $exitCode = $LASTEXITCODE

        $turnLines = @()
        $speakerIds = @()
        if (Test-Path -LiteralPath $rttmPath) {
            $turnLines = @(Get-Content -LiteralPath $rttmPath | Where-Object {
                $_ -match '^\s*SPEAKER\s+'
            })
            $speakerIds = @(
                $turnLines | ForEach-Object {
                    $fields = ($_ -split '\s+')
                    if ($fields.Length -ge 8) { $fields[7] }
                } | Where-Object { $_ } | Sort-Object -Unique
            )
        }

        $success = ($exitCode -eq 0 -and (Test-Path -LiteralPath $rttmPath) -and $turnLines.Count -gt 0)
        Write-Host "Exit code: $exitCode"
        Write-Host "RTTM turns: $($turnLines.Count)"
        Write-Host "Local speaker IDs: $($speakerIds -join ', ')"
        Write-Host "Log: $logPath"
        Write-Host "RTTM: $rttmPath"

        return [pscustomobject]@{
            preset = $Preset
            success = $success
            exit_code = $exitCode
            rttm_path = $rttmPath
            log_path = $logPath
            turn_count = $turnLines.Count
            local_speaker_ids = $speakerIds
            local_speaker_count = $speakerIds.Count
        }
    }

    $offline = Invoke-NemoPreset -Preset "v3-offline" -Suffix "v3_offline"
    $streaming = Invoke-NemoPreset -Preset "v3-streaming" -Suffix "v3_streaming"

    $metadata = [ordered]@{
        experiment = "second_scene_nemotron_v3_diarization"
        created_utc = [DateTime]::UtcNow.ToString("o")
        source_audio = [ordered]@{
            path = $sourcePath
            size_bytes = $sourceSize
            sha256 = $sourceHash
            codec = $sourceStream.codec_name
            sample_rate = [int]$sourceStream.sample_rate
            channels = [int]$sourceStream.channels
            channel_layout = $sourceStream.channel_layout
            bits_per_sample = $sourceStream.bits_per_sample
        }
        selected_channel_1_based = $Channel
        selected_channel_0_based_ffmpeg_index = $channelIndex
        extracted_audio = [ordered]@{
            channels = [int]$monoStream.channels
            sample_rate = [int]$monoStream.sample_rate
            codec = $monoStream.codec_name
            bits_per_sample = $monoStream.bits_per_sample
            temporary_path = $monoWav
            deleted_after_run = $true
        }
        inference = [ordered]@{
            model = "nemotron-3-diarization"
            device = "cpu"
            presets = @($offline, $streaming)
            identity_labels_used = $false
            note = "NeMo speaker IDs are local anonymous clusters. They are not character names and must not be compared literally across presets or scenes."
        }
    }

    $metadataPath = Join-Path $outputPath "run_metadata.json"
    $metadata | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $metadataPath -Encoding UTF8

    Write-Host "========== SECOND-SCENE RUN SUMMARY =========="
    Write-Host "Output directory: $outputPath"
    Write-Host "Metadata: $metadataPath"
    Write-Host "Offline success: $($offline.success)"
    Write-Host "Streaming success: $($streaming.success)"
    if (-not $offline.success -or -not $streaming.success) {
        Write-Warning "At least one preset did not complete successfully. Inspect its log before rerunning."
        exit 2
    }
}
finally {
    if (Test-Path -LiteralPath $monoWav) {
        Remove-Item -LiteralPath $monoWav -Force -ErrorAction SilentlyContinue
    }
}
