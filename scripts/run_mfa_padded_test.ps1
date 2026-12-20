$ErrorActionPreference = 'Stop'

$sourceAudio = 'C:\SupraVoice_Benchmark\samples\fmv_0200_channel03_full.wav'
$paddedAudio = 'C:\SupraVoice_Benchmark\results\test_segment_003_padded.wav'
$textFile = 'C:\SupraVoice_Benchmark\results\test_segment_003.txt'
$outDir = 'C:\SupraVoice_Benchmark\results\mfa_alignment_padded_test'
$outFile = Join-Path $outDir 'test_segment_003_padded.json'

$clipStart = 9.40
$clipDuration = 13.23
$sourceOffset = $clipStart

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    throw 'FFmpeg was not found in PATH.'
}
if (-not (Get-Command mfa -ErrorAction SilentlyContinue)) {
    throw 'MFA command not found. Activate the SupraVoice alignment Conda environment first: conda activate supravoice-align'
}
if (-not (Test-Path $sourceAudio)) { throw "Source audio not found: $sourceAudio" }
if (-not (Test-Path $textFile)) { throw "Transcript file not found: $textFile" }

New-Item -ItemType Directory -Force -Path $outDir | Out-Null

Write-Host 'Creating padded audio clip...'
Write-Host "Source interval: $clipStart - $([math]::Round($clipStart + $clipDuration, 2)) seconds"
& ffmpeg -hide_banner -y `
    -ss $clipStart `
    -i $sourceAudio `
    -t $clipDuration `
    -vn `
    -ac 1 `
    -ar 16000 `
    -c:a pcm_s16le `
    $paddedAudio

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
    throw "This test expects MFA 3.4.x or 4.x. Detected: $version. Do not run an unverified command; send the version output."
}

Write-Host "Using: mfa $alignCommand"
Write-Host 'Aligning the same transcript with 0.5 seconds of leading context and trailing context.'

& mfa $alignCommand `
    $paddedAudio `
    $textFile `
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

Write-Host "`n========== PADDED ALIGNMENT COMPLETE =========="
Write-Host "Output: $outFile"
Write-Host "IMPORTANT: MFA times are relative to this padded clip. Add $sourceOffset seconds to map them to the original source audio."
Get-Item $outFile | Select-Object FullName, Length | Format-List
