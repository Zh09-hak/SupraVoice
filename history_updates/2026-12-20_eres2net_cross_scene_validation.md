# 2026-12-20 — ERes2Net three-scene validation added

## Scope

Added a dedicated validation runner for the exact embedding model used by Speaker Registry v2: 3D-Speaker ERes2Net through the existing Sherpa-ONNX adapter.

The experiment reuses the three already-reviewed Mafia III scenes. No new scene selection or manual re-review is required.

## Evaluation data

- Scene 1: owner-reviewed single-speaker rows from reference/fmv_0200_channel03_reference_candidates.csv. These form the reference gallery.
- Scene 2: only the seven previously owner-confirmed Donovan and Lincoln crops in reference/verified_cross_scene_enrollment_anchors.csv. The mixed police-radio/Lincoln overlap remains excluded. Scene-1 comparison crops in that manifest are skipped to avoid duplicating the larger Scene-1 annotation set.
- Scene 3: owner-reviewed single-speaker rows from results/scene3/scene3_reference.csv. This includes known gallery characters and open-set characters not present in the Scene-1 gallery.

A 1.5-second minimum duration is applied. Non-speech events, overlaps, multi-speaker rows, unreviewed rows, and shorter clips are excluded. Display labels are resolved through the exact project speaker catalog; aliases such as "Senator Blade" are mapped to the canonical speaker ID.

## Files added

- scripts/supravoice_eres2net_cross_scene_validation.py
- tests/test_eres2net_cross_scene_validation.py
- docs/ERES2NET_CROSS_SCENE_VALIDATION.md

Updated:
- .gitignore — local ERes2Net embeddings.npz is excluded from Git.
- .github/workflows/python-core-tests.yml — compile and CLI-help smoke checks cover the runner.
- NEXT_PHASE_PLAN.md — marks speaker review/enrollment as completed and makes this validation the active milestone.

## Method

The runner extracts embeddings from audio intervals only. It does not pass transcript text, speaker labels, or identity IDs to ERes2Net. It then performs post-hoc evaluation:

1. Pairwise cosine distributions grouped by same/different speaker and same/cross scene.
2. Scene-1 duration-weighted speaker centroids used as a gallery.
3. Held-out Scene-2 and Scene-3 top-1 retrieval results for characters present in the gallery.
4. Open-set similarity scores for Scene-3 characters absent from the gallery.
5. An exploratory threshold sweep for descriptive known-speaker recall and unknown rejection.

The threshold sweep is not production calibration. Pairwise scores are correlated within speakers and scenes. No threshold is written to project.json, no automatic assignment is performed, and reference/speaker_registry.v2.json is not modified.

## Owner run procedure

First validate the annotations, source WAVs, mono layout, and crop bounds:

    python scripts/supravoice_eres2net_cross_scene_validation.py --validate-only

Then run ERes2Net locally:

    python scripts/supravoice_eres2net_cross_scene_validation.py --threads 4

Outputs are written under results/eres2net_cross_scene_validation/. The embeddings.npz file contains voice-derived biometric vectors and is deliberately Git-ignored; only the aggregate report and CSV analysis artifacts should be committed.


## Input validation result — GitHub Actions

The new validate-only smoke check passed against the actual committed audio and annotation files. It confirmed:

| Scene | Audio duration | Eligible anchors |
|---|---:|---:|
| Scene 1 | 573.70 s | 35 |
| Scene 2 | 82.79 s | 7 |
| Scene 3 | 284.62 s | 56 |
| **Total** | — | **98** |

Excluded by the configured 1.5-second minimum: 27 short Scene-1 rows and 32 short Scene-3 rows. One Scene-1 multi-speaker row was also excluded. Seven Scene-1 control crops in the Scene-2 anchor manifest were intentionally skipped because Scene 1 already has the larger reviewed reference set.

The input validation passed timestamp bounds and the expected mono 48 kHz source layout for all three WAV files. This confirms the experiment inputs are structurally ready; it does not yet measure ERes2Net similarity or recognition quality. The owner still needs to run the real ONNX embedding extraction locally.
