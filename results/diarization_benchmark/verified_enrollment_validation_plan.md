# Verified Enrollment Validation — SupraVoice Speaker Registry

**Status:** ready to run (ECAPA-only; no diarization rerun required)
**Prerequisite:** owner listening review of the 16 cross-scene A/B clips, committed as `ec63149` (`results/cross_scene_validation/fmv_0620_a3_donovan_counterfeiter_0/review_clips/review_queue.csv`).

## Why this stage exists

The cross-scene probe produced ranked candidates, and the owner confirmed them by ear:

| Anonymous cluster | Verified identity | Evidence |
|---|---|---|
| `scene2/speaker_2` | Donovan | 4 scene-2 clips `same`; 3 scene-1 clips `same` (old TV/radio timbre noted) |
| `scene2/speaker_1` | Lincoln | 3 scene-2 clips `same`; 2 scene-1 clips `same` |
| `scene2/speaker_3` | radio police voice, mixed | `uncertain`; overlaps Lincoln; **no identity assignment** |
| `part03/speaker_2` (scene 1) | Senator Blake | 2 clips `different` vs Donovan — confirmed negatives |

Cosine rankings are not calibrated identity probabilities. Before building an automatic Speaker Registry we must measure how well the existing ECAPA model separates **confirmed same-character** pairs from **confirmed different-character** pairs, and whether channel-aware enrollment prototypes are reliable.

## Inputs (14 verified identity clips)

- **Donovan — direct channel (scene 2):** `S2_DON_CAND_01` 15.031–18.909, `S2_DON_CAND_02` 23.151–26.339, `S2_DON_CAND_03` **trimmed to 40.879–47.369** (the first 0.388 s of the original interval overlaps `scene2/speaker_3`; context padding is disabled for this clip so the crop cannot re-enter the overlap), `S2_DON_CAND_04` 56.741–70.159.
- **Donovan — radio_tv channel (scene 1):** `S1_DON_01` 252.26–255.07, `S1_DON_02` 257.68–259.72, `S1_DON_03` 270.90–272.56. Kept as a **separate enrollment domain**, not blended into the direct prototype.
- **Lincoln — direct (scene 2):** `S2_LIN_CAND_01` 12.311–14.379, `S2_LIN_CAND_02` 19.281–20.819, `S2_LIN_CAND_03` 48.141–49.739.
- **Lincoln — direct (scene 1):** `S1_LIN_01` 113.13–114.67, `S1_LIN_02` 381.52–383.12.
- **Senator Blake — direct (scene 1, negatives):** `S1_SEN_01` 245.22–246.93, `S1_SEN_02` 264.59–269.56.
- **Excluded:** `S2_OVERLAP_01` (32.001–40.879) and `S2_OVERLAP_02` (36.231–39.169). Mixed radio police + Lincoln; preserved as an overlap-handling test inventory only.

Times are read at runtime from the filled `review_queue.csv`. The parser accepts both decimal dot and decimal comma (`15,031`), because PowerShell `Export-Csv` wrote the current file with comma decimals under the owner's locale.

## Pair design

All unordered pairs of the 14 clips: **91 pairs = 32 same-character + 59 different-character**.

- Same: Donovan×Donovan 21 (12 cross-scene, incl. direct×radio_tv), Lincoln×Lincoln 10 (6 cross-scene), Senator×Senator 1.
- Different: Donovan×Lincoln 35, Donovan×Senator 14, Lincoln×Senator 10.

Every pair is reported with channel-pair (`direct|direct`, `direct|radio_tv`, `radio_tv|radio_tv`) and scene relation (`within_scene1`, `within_scene2`, `cross_scene`).

## Enrollment galleries and leave-one-out check

Four channel-aware galleries: `Donovan|direct` (4), `Donovan|radio_tv` (3), `Lincoln|direct` (5), `Senator Blake|direct` (2). Prototypes are duration-weighted centroids (weight capped at 4 s), L2-normalized — same construction as the existing registry probes.

For each clip, the own-channel prototype is rebuilt **without that clip** (leave-one-out), then compared against all other-character galleries. Reported: own-LOO cosine, cross-channel own-gallery cosine (Donovan), best other-character cosine, margin, top-1 gallery character accuracy. Senator Blake's gallery has only one remaining anchor after LOO and is flagged as weak.

## Metrics and caveats

- Min/median/mean/max cosine per group; separation gap = min positive − max negative.
- A diagnostic EER-like operating point is reported **only as a diagnostic**. Three identities and two scenes, with correlated clips from the same NeMo clusters, cannot calibrate a production threshold.
- No automatic identity assignment or merging anywhere in this stage.
- Character labels are used only to group pairs after label-blind embedding extraction.

## Run

From the repository root, in the same PowerShell session used for the previous 3D-Speaker runs:

```powershell
git pull
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_supravoice_verified_enrollment_validation.ps1
```

Requirements: `python` with torch/torchaudio/soundfile/numpy, the 3D-Speaker checkout at `C:\SupraVoice_Benchmark\tools\3D-Speaker`, the local first-scene WAV `samples\fmv_0200_channel03_full.wav`, and the committed second-scene mono WAV. No ffmpeg, no NeMo, no GPU needed (CPU, a few minutes).

## Outputs

`results/verified_enrollment_validation/`:

- `verified_enrollment_validation.summary.json`
- `verified_enrollment_validation.report.md`
- `verified_enrollment_validation.enrollment_manifest.csv`
- `verified_enrollment_validation.pairwise_all.csv` (91 labeled pairs)
- `verified_enrollment_validation.loo_prototype_scores.csv`
- `verified_enrollment_validation.gallery_prototype_similarity.csv`
- `verified_enrollment_validation.embeddings.npz`
- `run.log`

## After this run

1. Review the report; check cross-scene and cross-channel positive cosines against the negative ceiling.
2. Grow the confirmed set with more characters (Giorgi, Marcano, Ellis, Father James, Sammy, Danny) using the same targeted A/B listening workflow — the negative pool is the bottleneck for open-set `unknown` handling.
3. Only then calibrate an acceptance threshold on a held-out set and report false-merge / false-split / abstention rates separately.
