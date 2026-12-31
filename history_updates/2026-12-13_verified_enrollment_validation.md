# SupraVoice — verified enrollment validation preparation
Date: 2026-12-13

## Human review incorporated

The owner completed the targeted second-scene listening review:

- `scene2/speaker_2` was identified as Donovan in all four reviewed clips.
- `scene2/speaker_1` was identified as Lincoln in all three reviewed clips.
- The two negative comparison clips were identified as Senator Blake, not Donovan.
- The long overlap interval contains a police-radio voice overlapping Lincoln;
  it is not a clean enrollment sample.

## Evaluation anchors

Added `reference/verified_cross_scene_enrollment_anchors.csv` with 14 owner-reviewed crops:
- Donovan: 3 scene-1 broadcast-filtered + 4 scene-2 anchors.
- Lincoln: 2 scene-1 + 3 scene-2 anchors.
- Senator Blake: 2 scene-1 negative-reference anchors.

The scene-2 Donovan crop originally at 40.491–47.369 s is trimmed to
40.879–47.369 s to remove the first 0.388 s overlapping the radio speaker.

## New experiment

Added `scripts/run_supravoice_verified_enrollment_validation.py`. It reuses the
existing 3D-Speaker ECAPA helper and produces all-pairs cosine scores plus
scene-1-gallery rankings for scene-2 anchors. It does not rerun NeMo, alter
audio, fine-tune ECAPA or merge identities.

Run:
```powershell
python .\scripts\run_supravoice_verified_enrollment_validation.py --validate-only
python .\scripts\run_supravoice_verified_enrollment_validation.py
```

Outputs go to
`results/cross_scene_validation/fmv_0620_a3_donovan_counterfeiter_0/verified_enrollment_validation/`.
The embedding NPZ is intentionally Git-ignored. The experiment is a small
closed-set diagnostic, not open-set calibration or a representative benchmark.
