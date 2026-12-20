$ErrorActionPreference = 'Stop'

$audio = 'C:\SupraVoice_Benchmark\results\test_segment_003.wav'
$text  = 'C:\SupraVoice_Benchmark\results\test_segment_003.txt'
$outDir = 'C:\SupraVoice_Benchmark\results\mfa_alignment_test'
$outFile = Join-Path $outDir 'test_segment_003.json'

if (-not (Get-Command mfa -ErrorAction SilentlyContinue)) {
    throw 'MFA command not found. Activate the SupraVoice alignment Conda environment first: conda activate supravoice-align'
}
if (-not (Test-Path $audio)) { throw "Audio file not found: $audio" }
if (-not (Test-Path $text))  { throw "Transcript file not found: $text" }

New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$version = (& mfa version 2>&1 | Out-String).Trim()
Write-Host "MFA version: $version"

# MFA 3.4.x uses the Hugging Face model command name align_one_hf.
# MFA 4.x is planned to promote this command to align_one.
if ($version -match '3\.4\.') {
    $alignCommand = 'align_one_hf'
} elseif ($version -match '4\.') {
    $alignCommand = 'align_one'
} else {
    throw "This test script expects MFA 3.4.x or 4.x. Detected: $version. Do not run a legacy command blindly; send this version string first."
}

Write-Host "Using command: mfa $alignCommand"
Write-Host 'Model: MontrealCorpusTools/english_mfa'
Write-Host 'Mode: CPU forced alignment of the supplied transcript (not ASR).'

& mfa $alignCommand `
    $audio `
    $text `
    'MontrealCorpusTools/english_mfa' `
    $outFile `
    --output_format json `
    --use_g2p `
    -j 1

if ($LASTEXITCODE -ne 0) {
    throw "MFA alignment failed with exit code $LASTEXITCODE. Keep the console output and send it for troubleshooting."
}

if (-not (Test-Path $outFile)) {
    Get-ChildItem $outDir -Force | Select-Object Name, Length | Format-Table -AutoSize
    throw "MFA returned success but the expected JSON was not found at: $outFile"
}

Write-Host "`n========== ALIGNMENT OUTPUT =========="
Get-Item $outFile | Select-Object FullName, Length | Format-List
Write-Host 'Open the JSON and check that each word has a start/end interval.'
