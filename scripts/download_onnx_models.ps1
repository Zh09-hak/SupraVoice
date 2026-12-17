# Run from the repository root. Downloads about 800 MB into models\ (ignored by Git).
# These Hugging Face links are the ones that worked on the owner's PC.
$ErrorActionPreference = "Stop"

function Get-Model($url, $path, $minBytes) {
    if ((Test-Path $path) -and ((Get-Item $path).Length -ge $minBytes)) { Write-Host "ok  $path"; return }
    New-Item -ItemType Directory -Force (Split-Path $path) | Out-Null
    curl.exe -L --fail -o $path $url
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $path) -or (Get-Item $path).Length -lt $minBytes) {
        throw "Download failed or file too small: $path"
    }
    Write-Host "ok  $path"
}

$asr = "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/resolve/main"
$dir = "models\sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
Get-Model "$asr/encoder.int8.onnx" "$dir\encoder.int8.onnx" 600MB
Get-Model "$asr/decoder.int8.onnx" "$dir\decoder.int8.onnx" 5MB
Get-Model "$asr/joiner.int8.onnx"  "$dir\joiner.int8.onnx"  1MB
Get-Model "$asr/tokens.txt"        "$dir\tokens.txt"        5KB

$sv = "https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/main"
Get-Model "$sv/3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx" "models\sherpa\3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx" 20MB
Get-Model "$sv/wespeaker_en_voxceleb_resnet34_LM.onnx"            "models\sherpa\wespeaker_en_voxceleb_resnet34_LM.onnx"            20MB
