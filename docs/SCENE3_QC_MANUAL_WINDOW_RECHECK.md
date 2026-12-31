# Scene 3 — QC-selected manual-window recheck

## Goal

Test whether four unresolved Scene 3 timing outliers improve when WhisperX receives the independently verified utterance interval as its crop window, with the standard 0.15 s padding.

This is a targeted crop/alignment diagnostic, not an independent prediction benchmark: input windows are taken from the owner's verified utterance-level timing reference. It must not replace the original full-scene alignment or production timestamps.

## Selected utterances

Input manifest: `reference/utterance_timing/scene3_qc_manual_window_recheck_input.csv`.

| Line | Reason selected | Existing full-scene observation |
|---|---|---|
| scene3_L005 | Low-score final word at crop end | End boundary is about 240 ms early; final `that.` score 0.187 |
| scene3_L018 | Low-score final word at crop end | End boundary is about 550 ms early; final `two.` score 0.142. The owner-confirmed L018/L019 speech overlap must be preserved |
| scene3_L020 | Both crop edges near; low-score first word | Start/end boundaries are about 239/341 ms early. Owner confirmed no L019/L020 speech overlap |
| scene3_L037 | Hard crop-end warning without low boundary-word score | End boundary is about 260 ms early; final word score 0.536 |

Previously investigated lines L029 and L041 are intentionally excluded; their manual-window recheck already exists. Do not repeat GT029 or the known manual-window experiments.

## Run

From the repository root, using the dedicated Python 3.13 WhisperX environment:

~~~powershell
.\.venv-whisperx\Scripts\python.exe scripts\supravoice_force_align.py --audio samples\fmv_0391_channel03.wav --input reference\utterance_timing\scene3_qc_manual_window_recheck_input.csv --output results\alignment\scene3_qc_manual_window_recheck_150ms.json --language en --device cpu --model-name WAV2VEC2_ASR_BASE_960H --threads 4 --padding-seconds 0.15
~~~

## Interpretation

Compare the new word envelopes against the original full-scene alignment and the verified manual intervals. Check whether words previously pinned to crop boundaries move to plausible positions and whether the result creates any new cross-utterance conflicts.

For L018/L019, preserve the owner-confirmed real overlap. For L019/L020, preserve the owner's no-overlap verdict. A successful `aligned` status alone is not proof of correctness.

## Return

Commit only:

- `results/alignment/scene3_qc_manual_window_recheck_150ms.json`

Do not modify:

- `results/alignment/scene3_whisperx_alignment_reviewed.json`
- `reference/utterance_timing/scene3_utterance_timing_annotations.csv`
- any production timestamps or speaker assignments.
