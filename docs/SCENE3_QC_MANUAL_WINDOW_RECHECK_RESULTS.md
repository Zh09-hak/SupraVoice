# Scene 3 — QC-selected manual-window recheck results

## Scope and provenance

The owner ran the prepared four-utterance diagnostic with WhisperX `WAV2VEC2_ASR_BASE_960H` on CPU and the standard 0.15 s padding.

- Input: `reference/utterance_timing/scene3_qc_manual_window_recheck_input.csv`.
- Output: `results/alignment/scene3_qc_manual_window_recheck_150ms.json`.
- Baseline: `results/alignment/scene3_whisperx_alignment_reviewed.json`.
- Reference: the four corresponding `verified` rows in `reference/utterance_timing/scene3_utterance_timing_annotations.csv`.
- Commit: [`6a5a7ab`](https://github.com/Zh09-hak/SupraVoice/commit/6a5a7abecc4c50876297a5ab11ca540968405ad0).

This is a crop/alignment diagnostic, not an independent boundary-prediction benchmark: the crop windows were anchored to the owner's verified utterance intervals. It does not authorize replacing production timestamps.

## Results

Boundary error is calculated as aligned word-envelope boundary minus the verified utterance boundary. Negative values mean the aligned envelope is early.

| Line | Verified interval (s) | Original full-scene error (start/end) | Manual-window error (start/end) | Interpretation |
|---|---:|---:|---:|---|
| L005 | 26.550–28.700 | −148 / −240 ms | −150 / +110 ms | End improved by 350 ms. Start did not improve: `It's` is at the crop start with score 0.000. |
| L018 | 61.300–63.900 | −48 / −550 ms | −49 / −213 ms | End improved by 337 ms; the final `two.` remains low-scoring (0.397). |
| L020 | 64.650–65.950 | −239 / −341 ms | −150 / −296 ms | Start improved by 89 ms and end by 45 ms; `It's` is still at the crop start with score 0.343. |
| L037 | 129.200–132.900 | +1 / −260 ms | +11 / +9 ms | Both boundaries are now within 11 ms of the verified reference. |

All four rows returned technical status `aligned`: 40 word records, zero unaligned words, zero errors. The output reports zero overlap regions within this four-row batch. Since L019 was not included, this result says nothing new about the L018/L019 or L019/L020 pairwise overlap decisions.

## Interpretation and retained decisions

- **L037:** successful targeted recheck. Keep the diagnostic result; do not copy its timestamps into production automatically.
- **L005:** the final boundary improved, but the first word remains pinned to the beginning of the available crop with a zero score. This is the clearest remaining crop-context question and is selected for one isolated left-context diagnostic.
- **L018:** the end moved substantially closer to the reference, but remains 213 ms early. Preserve the owner's confirmed real overlap between L018 and L019. Do not widen the end blindly into the neighboring speaker's passage.
- **L020:** both boundaries moved in the right direction only slightly; its first word remains at the crop start. Preserve the owner's confirmed no-overlap verdict between L019 and L020. Do not widen the start blindly into L019.
- A word-envelope endpoint and a manually marked whole-utterance endpoint are not necessarily identical when the reference includes audible tails, breaths, or reverberation. Remaining differences should not automatically be attributed to model error.

The diagnostic did not modify the original full-scene alignment, manual reference CSV, speaker labels, overlap decisions, or production timestamps. Do not increase global padding based on these four rows.

## Next controlled experiment

The next test is isolated to L005 and adds left-side context only. It keeps the right crop boundary unchanged and uses the standard 0.15 s CLI padding. See `docs/SCENE3_L005_LEFT_CONTEXT_RECHECK.md`.

The purpose is to determine whether the first token moves off the crop boundary and receives a more plausible alignment score when the crop begins 300 ms before the verified utterance start. Keep this output separate from all production and baseline artifacts.
