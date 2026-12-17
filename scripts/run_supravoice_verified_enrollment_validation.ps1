param(
    [string]$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$SpeakerLabRoot = "C:\SupraVoice_Benchmark\tools\3D-Speaker",
    [int]$Threads = 4
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$scene1 = Join-Path $RepoRoot "samples\fmv_0200_channel03_full.wav"
$scene2 = Join-Path $RepoRoot "results\cross_scene_validation\fmv_0620_a3_donovan_counterfeiter_0\fmv_0620_channel03.wav"
$queue = Join-Path $RepoRoot "results\cross_scene_validation\fmv_0620_a3_donovan_counterfeiter_0\review_clips\review_queue.csv"
$script = Join-Path $RepoRoot "scripts\supravoice_verified_enrollment_validation.py"
$outputDir = Join-Path $RepoRoot "results\verified_enrollment_validation"

foreach ($requiredPath in @($scene1, $scene2, $queue, $script)) {
    if (-not (Test-Path -LiteralPath $requiredPath -PathType Leaf)) {
        throw "Required file not found: $requiredPath"
    }
}

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "Required command is not available in this PowerShell session: python"
}
if (-not (Test-Path -LiteralPath $SpeakerLabRoot -PathType Container)) {
    throw "3D-Speaker repository not found: $SpeakerLabRoot"
}
if ($Threads -lt 1) {
    throw "Threads must be >= 1."
}

New-Item -ItemType Directory -Force -Path $outputDir | Out-Null
$logPath = Join-Path $outputDir "run.log"

Write-Host "VERIFIED ENROLLMENT VALIDATION (ECAPA-only, no diarization rerun)"
Write-Host "Scene 1 WAV: $scene1"
Write-Host "Scene 2 WAV: $scene2"
Write-Host "Review queue: $queue"
Write-Host "Output: $outputDir"

& python $script `
    --scene1-wav $scene1 `
    --scene2-wav $scene2 `
    --review-queue $queue `
    --output-dir $outputDir `
    --speakerlab-root $SpeakerLabRoot `
    --threads $Threads 2>&1 | Tee-Object -FilePath $logPath
$exitCode = $LASTEXITCODE
if ($exitCode -ne 0) {
    throw "Verified enrollment validation failed. Exit code: $exitCode. Inspect $logPath"
}

Write-Host ""
Write-Host "COMPLETE"
Write-Host "Summary: $outputDir\verified_enrollment_validation.summary.json"
Write-Host "Report:  $outputDir\verified_enrollment_validation.report.md"
Write-Host "Pairs:   $outputDir\verified_enrollment_validation.pairwise_all.csv"
Write-Host "LOO:     $outputDir\verified_enrollment_validation.loo_prototype_scores.csv"
Write-Host "Log:     $logPath"
Write-Host "No automatic speaker-identity assignment was performed."
