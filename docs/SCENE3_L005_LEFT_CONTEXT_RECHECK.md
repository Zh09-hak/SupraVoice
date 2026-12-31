# Scene 3 — isolated L005 left-context recheck

## Why this single-line test

The 150 ms manual-window diagnostic improved L005's end error from −240 ms to +110 ms, but its first token, `It's`, remained exactly at the audio crop start (26.400 s) with alignment score 0.000. Its verified utterance start is 26.550 s.

This test adds 150 ms of context on the **left only** while preserving the same right crop boundary as the previous run:

- Verified utterance start: 26.550 s.
- New manifest start: 26.400 s.
- CLI padding: 0.150 s.
- Resulting crop start: 26.250 s (300 ms before the verified start).
- Manifest end and resulting crop end remain 28.700 s and 28.850 s.

Only L005 is included, so no neighboring utterance is added to this diagnostic crop.

## Run

From the repository root, with the dedicated Python 3.13 WhisperX environment:

~~~powershell
.\.venv-whisperx\Scripts\python.exe scripts\supravoice_force_align.py --audio samples\fmv_0391_channel03.wav --input reference\utterance_timing\scene3_l005_left_context_recheck_input.csv --output results\alignment\scene3_l005_left_context_recheck_300ms.json --language en --device cpu --model-name WAV2VEC2_ASR_BASE_960H --threads 4 --padding-seconds 0.15
~~~

## What to compare

Compare the new word envelope and first-token score with:

- Original full-scene L005: start 26.402 s, end 28.460 s.
- Previous 150 ms manual-window L005: start 26.400 s, end 28.810 s; first token `It's` score 0.000.
- Verified utterance reference: 26.550–28.700 s.

A useful outcome is that `It's` no longer sits exactly at the crop boundary and its placement/score becomes more plausible. If it remains pinned or low-scoring, do not keep widening global padding; retain the evidence and treat L005 as unresolved for a possible focused audio review.

## Safety of the experiment

Commit only the new output JSON. Do not modify the verified annotation CSV, original full-scene alignment, previous four-line diagnostic, speaker assignments, overlap decisions, or production timestamps.
