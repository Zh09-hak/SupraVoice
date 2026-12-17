# Run from the repository root. Downloads about 500 MB into models/ (ignored by Git).
$ErrorActionPreference = "Stop"
$base = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
New-Item -ItemType Directory -Force models\sherpa | Out-Null

curl.exe -L --fail -o models\sherpa\3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx "$base/speaker-recongition-models/3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx"
if ($LASTEXITCODE -ne 0) { throw "Voice model download failed" }

$name = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
curl.exe -L --fail -o models\$name.tar.bz2 "$base/asr-models/$name.tar.bz2"
if ($LASTEXITCODE -ne 0) { throw "ASR model download failed" }
tar -xjf models\$name.tar.bz2 -C models
if ($LASTEXITCODE -ne 0) { throw "Unpacking failed" }
Remove-Item models\$name.tar.bz2
