$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

$predictions = @(
    "ECAPA=results/ecapa_whisperx_speaker_count_test/fmv_0200_channel03_auto.audit.json",
    "Pyannote=results/large_v3_server_batch/pyannote_diarization.json",
    "NeMo_Offline=results/nemotron_diarization/full_scene/full_v3_offline.rttm",
    "NeMo_Streaming=results/nemotron_diarization/full_scene/full_v3_streaming.rttm",
    "3D_Speaker=results/3d_speaker/fmv_0200_channel03_full.json",
    "CAMpp_VoxCeleb=results/3d_speaker_camplus_voxceleb/fmv_0200_channel03_full.json",
    "ECAPA_3DSpeaker=results/3d_speaker_ecapa_voxceleb/fmv_0200_channel03_full.json",
    "ERes2Net_Short=results/3d_speaker_eres2net_short/fmv_0200_channel03_full.json",
    "ERes2Net_VoxCeleb=results/3d_speaker_eres2net_voxceleb/fmv_0200_channel03_full.json",
    "ECAPA_Min1=results/3d_speaker_min1/fmv_0200_channel03_full.json",
    "No_Merge=results/3d_speaker_no_merge/fmv_0200_channel03_full.json",
    "UMAP_HDBSCAN=results/3d_speaker_umap_hdbscan/fmv_0200_channel03_full.json",
    "UMAP_Leaf=results/3d_speaker_umap_leaf/fmv_0200_channel03_full.json"
)

$arguments = @(
    "--status", "manual_verified",
    "--output", "results/diarization_benchmark/all_models_reproduced_metrics.json"
)

foreach ($prediction in $predictions) {
    $arguments += @("--prediction", $prediction)
}

python ".\scripts\supravoice_evaluate_diarization.py" @arguments

if ($LASTEXITCODE -ne 0) {
    throw "SupraVoice benchmark evaluator failed with exit code $LASTEXITCODE"
}

Write-Host "Benchmark metrics saved to results/diarization_benchmark/all_models_reproduced_metrics.json"
