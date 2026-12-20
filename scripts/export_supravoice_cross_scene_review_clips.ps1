[CmdletBinding()]
param(
    [string]$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$FfmpegExe = "C:\ffmpeg\bin\ffmpeg.exe",
    [switch]$Force
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$scene1 = Join-Path $RepoRoot "samples\fmv_0200_channel03_full.wav"
$scene2 = Join-Path $RepoRoot "results\cross_scene_validation\fmv_0620_a3_donovan_counterfeiter_0\fmv_0620_channel03.wav"
$outputDir = Join-Path $RepoRoot "results\cross_scene_validation\fmv_0620_a3_donovan_counterfeiter_0\review_clips"
$queuePath = Join-Path $outputDir "review_queue.csv"

foreach ($requiredPath in @($scene1, $scene2, $FfmpegExe)) {
    if (-not (Test-Path -LiteralPath $requiredPath -PathType Leaf)) {
        throw "Required file not found: $requiredPath"
    }
}

# Protect manual review work: refuse to overwrite a queue that already
# contains human verdicts unless -Force was explicitly requested.
if ((Test-Path -LiteralPath $queuePath -PathType Leaf) -and -not $Force) {
    $existingQueue = Import-Csv -LiteralPath $queuePath
    $filledVerdicts = @($existingQueue | Where-Object { -not [string]::IsNullOrWhiteSpace($_.human_verdict) })
    if ($filledVerdicts.Count -gt 0) {
        throw "review_queue.csv already contains $($filledVerdicts.Count) human verdict(s). Re-exporting would erase the manual review. Use -Force only if you intentionally want a fresh blank queue."
    }
}

New-Item -ItemType Directory -Force -Path $outputDir | Out-Null

$clips = @(
    [pscustomobject]@{ id="S2_DON_CAND_01"; group="Donovan_vs_Senator"; scene="scene2"; cluster="speaker_2"; start=15.031; end=18.909; compare="S1_DON_01 / S1_DON_02"; question="Does this voice match the first-scene Donovan samples rather than Senator Blake?" },
    [pscustomobject]@{ id="S2_DON_CAND_02"; group="Donovan_vs_Senator"; scene="scene2"; cluster="speaker_2"; start=23.151; end=26.339; compare="S1_DON_01 / S1_DON_02"; question="Check that this is the same voice as the other scene2 speaker_2 turns." },
    [pscustomobject]@{ id="S2_DON_CAND_03"; group="Donovan_vs_Senator"; scene="scene2"; cluster="speaker_2"; start=40.491; end=47.369; compare="S1_DON_01 / S1_DON_02"; question="Check cluster consistency; note the first 0.388 s overlaps scene2 speaker_3." },
    [pscustomobject]@{ id="S2_DON_CAND_04"; group="Donovan_vs_Senator"; scene="scene2"; cluster="speaker_2"; start=56.741; end=70.159; compare="S1_DON_01 / S1_DON_02"; question="Long clean anchor. Does this match Donovan? Also compare timbre with the shorter scene2 speaker_2 samples." },

    [pscustomobject]@{ id="S1_DON_01"; group="Donovan_vs_Senator"; scene="scene1"; cluster="part03/speaker_3"; start=252.260; end=255.070; compare="S2_DON_CAND_01"; question="First-scene reference candidate mapped post-hoc to Donovan." },
    [pscustomobject]@{ id="S1_DON_02"; group="Donovan_vs_Senator"; scene="scene1"; cluster="part03/speaker_3"; start=257.680; end=259.720; compare="S2_DON_CAND_04"; question="Second first-scene Donovan anchor." },
    [pscustomobject]@{ id="S1_DON_03"; group="Donovan_vs_Senator"; scene="scene1"; cluster="part03/speaker_3"; start=270.900; end=272.560; compare="S2_DON_CAND_04"; question="Third first-scene Donovan anchor; shorter sample." },
    [pscustomobject]@{ id="S1_SEN_01"; group="Donovan_vs_Senator"; scene="scene1"; cluster="part03/speaker_2"; start=245.220; end=246.930; compare="S2_DON_CAND_04"; question="Negative comparison candidate mapped post-hoc to Senator Blake." },
    [pscustomobject]@{ id="S1_SEN_02"; group="Donovan_vs_Senator"; scene="scene1"; cluster="part03/speaker_2"; start=264.590; end=269.560; compare="S2_DON_CAND_04"; question="Longer negative comparison candidate mapped post-hoc to Senator Blake." },

    [pscustomobject]@{ id="S2_LIN_CAND_01"; group="Lincoln_candidate"; scene="scene2"; cluster="speaker_1"; start=12.311; end=14.379; compare="S1_LIN_01 / S1_LIN_02"; question="Check if the voice matches Lincoln. This is a low-support automated candidate." },
    [pscustomobject]@{ id="S2_LIN_CAND_02"; group="Lincoln_candidate"; scene="scene2"; cluster="speaker_1"; start=19.281; end=20.819; compare="S1_LIN_01 / S1_LIN_02"; question="Check that this is the same voice as the other scene2 speaker_1 turns." },
    [pscustomobject]@{ id="S2_LIN_CAND_03"; group="Lincoln_candidate"; scene="scene2"; cluster="speaker_1"; start=48.141; end=49.739; compare="S1_LIN_01 / S1_LIN_02"; question="Third clean speaker_1 anchor." },
    [pscustomobject]@{ id="S1_LIN_01"; group="Lincoln_candidate"; scene="scene1"; cluster="part01/speaker_5"; start=113.130; end=114.670; compare="S2_LIN_CAND_01"; question="First-scene Lincoln cluster prototype; only one anchor, so evidence is weak." },
    [pscustomobject]@{ id="S1_LIN_02"; group="Lincoln_candidate"; scene="scene1"; cluster="part04/speaker_3"; start=381.520; end=383.120; compare="S2_LIN_CAND_03"; question="Second first-scene Lincoln candidate prototype; only one anchor, so evidence is weak." },

    [pscustomobject]@{ id="S2_OVERLAP_01"; group="Overlap_inspection"; scene="scene2"; cluster="speaker_3"; start=32.001; end=40.879; compare="S2_OVERLAP_02"; question="NeMo labels this long turn speaker_3. Is it one voice throughout? Listen for a second voice overlapping from 36.231 to 39.169." },
    [pscustomobject]@{ id="S2_OVERLAP_02"; group="Overlap_inspection"; scene="scene2"; cluster="speaker_1"; start=36.231; end=39.169; compare="S2_OVERLAP_01"; question="This speaker_1 interval is entirely inside the speaker_3 interval. Is it a distinct simultaneous voice or a diarization error?" }
)

# Write times with invariant-culture decimal dots so Python float() can
# parse them directly regardless of the owner's Windows locale.
$invariant = [System.Globalization.CultureInfo]::InvariantCulture

$queue = @()
foreach ($clip in $clips) {
    $source = if ($clip.scene -eq "scene1") { $scene1 } else { $scene2 }
    $duration = [Math]::Round(([double]$clip.end - [double]$clip.start), 3)
    if ($duration -le 0) {
        throw "Invalid clip interval for $($clip.id)."
    }

    $target = Join-Path $outputDir ($clip.id + ".wav")
    Write-Host ("Exporting {0}: {1:F3}-{2:F3} s" -f $clip.id, $clip.start, $clip.end)

    & $FfmpegExe -hide_banner -loglevel error -nostdin -y -i $source -ss $clip.start -t $duration -c:a pcm_s16le $target
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0 -or -not (Test-Path -LiteralPath $target -PathType Leaf)) {
        throw "FFmpeg failed to export $($clip.id). Exit code: $exitCode"
    }

    $queue += [pscustomobject]@{
        clip_id = $clip.id
        review_group = $clip.group
        scene = $clip.scene
        anonymous_cluster = $clip.cluster
        source_start_seconds = ([double]$clip.start).ToString("F3", $invariant)
        source_end_seconds = ([double]$clip.end).ToString("F3", $invariant)
        duration_seconds = $duration.ToString("F3", $invariant)
        compare_with = $clip.compare
        review_question = $clip.question
        filename = [System.IO.Path]::GetFileName($target)
        human_verdict = ""
        human_notes = ""
    }
}

$queue | Export-Csv -LiteralPath $queuePath -NoTypeInformation -Encoding UTF8

Write-Host ""
Write-Host "Exported $($clips.Count) clips."
Write-Host "Review queue: $queuePath"
Write-Host "Audio clips: $outputDir"
