$ErrorActionPreference = 'Stop'

$sourceAudio = 'C:\SupraVoice_Benchmark\samples\fmv_0200_channel03_full.wav'
$clipPath = 'C:\SupraVoice_Benchmark\results\mfa_single_utterance_test\holy_mother_clip.wav'
$textPath = 'C:\SupraVoice_Benchmark\results\mfa_single_utterance_test\holy_mother_clip.txt'
$outDir = 'C:\SupraVoice_Benchmark\results\mfa_single_utterance_test\alignment'
$outFile = Join-Path $outDir 'holy_mother_clip.json'

# The padded clip starts before the utterance and includes a short trailing context.
$clipStart = 9.40
$clipDuration = 3.40
$sourceOffset = $clipStart

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    throw 'FFmpeg was not found in PATH.'
}
if (-not (Get-Command mfa -ErrorAction SilentlyContinue)) {
    throw 'MFA command not found. Activate the environment first: conda activate supravoice-align'
}
if (-not (Test-Path $sourceAudio)) {
    throw "Source audio not found: $sourceAudio"
}

New-Item -ItemType Directory -Force -Path (Split-Path $clipPath) | Out-Null
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

# ASCII is sufficient for this English-only test and avoids PowerShell 5.1 UTF-8 BOM ambiguity.
[System.IO.File]::WriteAllText($textPath, 'Holy mother of God.', [System.Text.Encoding]::ASCII)

Write-Host 'Creating single-utterance audio clip...'
Write-Host "Original source interval: $clipStart - $([math]::Round($clipStart + $clipDuration, 2)) seconds"
& ffmpeg -hide_banner -y `
    -ss $clipStart `
    -i $sourceAudio `
    -t $clipDuration `
    -vn `
    -ac 1 `
    -ar 16000 `
    -c:a pcm_s16le `
    $clipPath
if ($LASTEXITCODE -ne 0) {
    throw "FFmpeg failed with exit code $LASTEXITCODE."
}

$version = (& mfa version 2>&1 | Out-String).Trim()
Write-Host "MFA version: $version"
if ($version -match '3\.4\.') {
    $alignCommand = 'align_one_hf'
} elseif ($version -match '4\.') {
    $alignCommand = 'align_one'
} else {
    throw "This script expects MFA 3.4.x or 4.x. Detected: $version. Send the version output before proceeding."
}

Write-Host "Running: mfa $alignCommand"
& mfa $alignCommand `
    $clipPath `
    $textPath `
    'MontrealCorpusTools/english_mfa' `
    $outFile `
    --output_format json `
    --use_g2p `
    -j 1
if ($LASTEXITCODE -ne 0) {
    throw "MFA alignment failed with exit code $LASTEXITCODE. Keep the console output."
}
if (-not (Test-Path $outFile)) {
    Get-ChildItem $outDir -Force | Select-Object Name, Length | Format-Table -AutoSize
    throw "Expected output was not created: $outFile"
}

Write-Host "`n========== SINGLE-UTTERANCE ALIGNMENT COMPLETE =========="
Write-Host "Audio: $clipPath"
Write-Host "Transcript: $textPath"
Write-Host "Output: $outFile"
Write-Host "MFA timestamps are relative to the clip. Add $sourceOffset seconds to get original source timestamps."
Get-Item $outFile | Select-Object FullName, Length | Format-List
