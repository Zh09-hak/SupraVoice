# Scene 3 — five-row alternate alignment-model comparison

## Goal

Compare `WAV2VEC2_ASR_BASE_960H` with `WAV2VEC2_ASR_LARGE_LV60K_960H` on the exact same five manually windowed utterances.

The BASE output already exists. This diagnostic changes only the aligner model; keep the audio, transcript text, input manifest, CPU device, thread count, and 0.15 s padding unchanged.

This batch is useful because it covers different failure patterns:
- L010 and L019: first-token crop-edge sensitivity.
- L018: paired overlapping-utterance context; preserve the owner's confirmed speech overlap.
- L046: a stale onset window was corrected by the manual crop, but the first word retained a low score.
- L052: the final word `thing` had a low score despite being well inside the crop, so it is not a simple edge-truncation case.

## Fixed input

Reuse the already committed manifest without editing it:

`reference/utterance_timing/scene3_qc_selective_retry_manual_window_input.csv`.

Audio: `samples/fmv_0391_channel03.wav`.

With 0.15 s padding, expected crops are:

| Line | Manifest interval | Crop interval |
|---|---:|---:|
| L010 | 36.650–38.300 s | 36.500–38.450 s |
| L018 | 61.300–63.900 s | 61.150–64.050 s |
| L019 | 63.500–64.550 s | 63.350–64.700 s |
| L046 | 157.550–161.000 s | 157.400–161.150 s |
| L052 | 175.850–176.600 s | 175.700–176.750 s |

Language: English. Device: CPU. Threads: 4. Padding: 0.15 s.

## Run

From the repository root, using the dedicated Python 3.13 WhisperX environment:

~~~powershell
.\.venv-whisperx\Scripts\python.exe scripts\supravoice_force_align.py --audio samples\fmv_0391_channel03.wav --input reference\utterance_timing\scene3_qc_selective_retry_manual_window_input.csv --output results\alignment\scene3_qc_selective_retry_manual_windows_large_lv60k.json --language en --device cpu --model-name WAV2VEC2_ASR_LARGE_LV60K_960H --threads 4 --padding-seconds 0.15
~~~

## Compare

Compare the LARGE output with the BASE output from the identical manifest:

`results/alignment/scene3_qc_selective_retry_manual_windows_150ms.json`.

For each line, compare:
- Technical status, missing/unaligned tokens, and malformed intervals.
- First and last word positions relative to the crop edges.
- Complete word-envelope positions, with the reminder that the owner reference is the **whole utterance**, not individual word boundaries.
- Low-score tokens and any major within-utterance timestamp shifts.
- Cross-utterance word-overlap candidates for L018/L019.

Model scores are diagnostic and are not calibrated probabilities across checkpoints. Do not select a winner by score magnitude alone.

## Preserve

- Preserve the owner's confirmed real speech overlap between L018 and L019.
- Preserve the owner's confirmed no-overlap verdict for L019/L020.
- Treat specific word-pair intersections as unreviewed model candidates only.
- Do not alter the manifest, transcript text, whole-utterance references, speaker labels, overlap review, prior result JSONs, or production timestamps.
- Do not change global/default padding, add new manual labels, or rerun full-scene alignment.

## Return

Commit only:

`results/alignment/scene3_qc_selective_retry_manual_windows_large_lv60k.json`.
