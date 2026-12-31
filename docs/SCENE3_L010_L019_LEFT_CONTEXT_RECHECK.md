# Scene 3 — L010/L019 isolated left-context recheck

## Goal

Determine whether adding left-side audio context moves the first aligned token away from the crop boundary for two unresolved cases:

- L010: `What` remains at the crop start with score 0.000.
- L019: `Then,` remains at the crop start with score 0.468.

This is a diagnostic only. The source windows are still anchored to verified **whole-utterance** timing intervals; they are not word-level gold boundaries.

## Input

`reference/utterance_timing/scene3_l010_l019_left_context_recheck_input.csv`.

| Line | Verified whole-utterance interval | New manifest interval | Resulting crop with 0.15 s padding |
|---|---:|---:|---:|
| L010 | 36.650–38.300 s | 36.500–38.300 s | 36.350–38.450 s |
| L018 | 61.300–63.900 s | unchanged | 61.150–64.050 s |
| L019 | 63.500–64.550 s | 63.350–64.550 s | 63.200–64.700 s |

L010 and L019 each receive an additional 150 ms of left context compared with the previous manual-window run, for 300 ms total before their verified utterance starts. Their right source boundaries are unchanged. L018 is repeated with its prior window as a comparison row so the run can report cross-utterance word intersections involving L019.

## Run

From the repository root, using the dedicated Python 3.13 WhisperX environment:

~~~powershell
.\.venv-whisperx\Scripts\python.exe scripts\supravoice_force_align.py --audio samples\fmv_0391_channel03.wav --input reference\utterance_timing\scene3_l010_l019_left_context_recheck_input.csv --output results\alignment\scene3_l010_l019_left_context_recheck_300ms.json --language en --device cpu --model-name WAV2VEC2_ASR_BASE_960H --threads 4 --padding-seconds 0.15
~~~

## Compare

Compare the first/last word envelopes and boundary-word scores with:

- Baseline: `results/alignment/scene3_whisperx_alignment_reviewed.json`.
- Prior five-row manual-window run: `results/alignment/scene3_qc_selective_retry_manual_windows_150ms.json`.

Pay particular attention to whether L010 `What` and L019 `Then,` move away from the crop start. A changed timestamp or nonzero score alone does not prove that a word is correctly heard or timed.

## Preserve

- Preserve the owner's confirmed real L018/L019 speech overlap, even if exact word-pair candidates change.
- Preserve the owner's confirmed no-overlap verdict for L019/L020.
- Do not alter transcripts, reference annotations, speaker assignments, overlap review decisions, baseline JSON, or production timestamps.
- Do not widen right-side context or global padding in this test.
- Commit only `results/alignment/scene3_l010_l019_left_context_recheck_300ms.json`.
