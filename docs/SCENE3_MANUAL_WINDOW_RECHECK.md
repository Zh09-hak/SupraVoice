# Scene 3 — manually anchored crop-window recheck

## Purpose

The 2-second padding diagnostic confirmed that the leading words in L029 and L041 can be aligned when they are included in the audio crop. It also showed that a wide crop can let WhisperX assign words from neighboring utterances to the current transcript.

The corrected dialogue CSV still contains the older crop-window starts for these two lines:
- L029: 96.080 s, while the verified utterance start is 94.950 s.
- L041: 142.500 s, while the verified utterance start is 140.750 s.

The corrected transcript added the leading words ("Now" and "So, first") without moving those starts. This diagnostic tests the narrower fix: use the manually verified utterance interval as the crop window and restore the standard 150 ms padding.

## Input

`reference/utterance_timing/scene3_manual_window_recheck_input.csv`

Only L029 and L041 are included. This file is a separate diagnostic manifest; do not replace the corrected production CSV or the canonical reference annotation.

## Run

From the repository root, using the dedicated Python 3.13 WhisperX environment:

~~~powershell
.\.venv-whisperx\Scripts\python.exe scripts\supravoice_force_align.py --audio samples\fmv_0391_channel03.wav --input reference\utterance_timing\scene3_manual_window_recheck_input.csv --output results\alignment\scene3_manual_window_150ms.json --language en --device cpu --model-name WAV2VEC2_ASR_BASE_960H --threads 4 --padding-seconds 0.15
~~~

## Review

Check:
- L029 begins with "Now" near 94.950 s and does not borrow words from the preceding utterance.
- L041 begins with "So," near 140.750 s, followed by "first", and does not borrow words from the preceding utterance.
- The remaining words are in plausible chronological order and have no unexplained cross-utterance conflicts.
- Compare each line against the 2-second diagnostic and the original 150 ms full-scene baseline.

Important: the crop windows in this diagnostic are taken from the verified manual utterance intervals. Therefore this is a controlled crop/alignment check, not an independent evaluation of utterance-boundary prediction accuracy. Keep its output separate from the canonical full-scene alignment and benchmark.

Do not edit production timestamps or rerun the full scene based only on this diagnostic.
