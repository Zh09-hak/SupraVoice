# Scene 3 — selective QC manual-window recheck

## Goal

Run a small, non-destructive forced-alignment diagnostic on five unresolved QC-selected utterances. The crop windows come from the owner's independently verified **whole-utterance** timing reference and use the standard 0.15 s padding.

This tests whether the previously flagged word envelopes move when the aligner receives the reviewed utterance windows. It is not an independent boundary-prediction benchmark and does not provide word-level ground truth.

## Selected rows

Input: `reference/utterance_timing/scene3_qc_selective_retry_manual_window_input.csv`.

| Line | Verified utterance interval (s) | Baseline envelope error (start/end) | Reason |
|---|---:|---:|---|
| L010 | 36.650–38.300 | −230 / −222 ms | First word `What` was placed at 36.420 s with score 0.0; the owner previously noted its audible onset is around 36.70 s. The utterance start is not a word-level boundary. |
| L018 | 61.300–63.900 | −49 / −213 ms | Included again only as the paired alignment context for L019, so the new output can report cross-utterance word intersections. |
| L019 | 63.500–64.550 | −248 / −20 ms | First word `Then,` was placed at 63.252 s with score 0.375 and is near the crop edge. |
| L046 | 157.550–161.000 | +240 / −191 ms | First word `Hold` was placed at the crop start (score 0.002); the original source window starts 390 ms after the verified utterance start. |
| L052 | 175.850–176.600 | −22 / −240 ms | Final word `thing` was placed at the crop end (score 0.060); the original source window ends 390 ms before the verified utterance end. |

The errors above compare the baseline aligned word envelope with the verified utterance interval. They do not measure individual word-boundary accuracy.

## Run

From the repository root, using the dedicated Python 3.13 WhisperX environment:

~~~powershell
.\.venv-whisperx\Scripts\python.exe scripts\supravoice_force_align.py --audio samples\fmv_0391_channel03.wav --input reference\utterance_timing\scene3_qc_selective_retry_manual_window_input.csv --output results\alignment\scene3_qc_selective_retry_manual_windows_150ms.json --language en --device cpu --model-name WAV2VEC2_ASR_BASE_960H --threads 4 --padding-seconds 0.15
~~~

## Review rules

- Compare each result with the baseline `results/alignment/scene3_whisperx_alignment_reviewed.json` and the manual-window reference intervals.
- For L018/L019, preserve the owner's confirmed real speech overlap. The new overlap detector is a diagnostic comparison, not an authority that can overturn the listening verdict.
- The owner also confirmed that L019/L020 do **not** overlap. L020 is not part of this batch; do not infer anything new about it.
- L010's 36.650 s reference is the start of the whole utterance, not the exact start of the word `What`. Keep the owner's approximate 36.70 s word-onset observation separate.
- A technical `aligned` status or a changed alignment score does not establish that the transcript is correct or that a word boundary is accurate.
- Do not change transcripts, speaker identities, overlap decisions, reference annotations, baseline JSON, or production timestamps.

## Return

Commit only:

- `results/alignment/scene3_qc_selective_retry_manual_windows_150ms.json`

Keep the input manifest and this instruction file as the prepared, versioned diagnostic specification. No full-scene alignment rerun is requested.
