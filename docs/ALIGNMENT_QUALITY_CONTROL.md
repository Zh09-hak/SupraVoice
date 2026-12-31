# Alignment Quality Control

## Purpose

The QC command inspects an existing WhisperX-style alignment JSON and writes a separate JSON report plus a Markdown summary. It does not load WhisperX, run inference, change timestamps, edit transcripts, or modify source annotations.

The QC report separates the technical alignment status from review warnings. A record marked aligned only means that the adapter returned word timestamps.

## Checks

- **Crop-edge proximity:** compares the chronologically first/last valid word timestamp with that record's recorded alignment audio window. The default warning threshold is 0.10 seconds. Negative margins mean a timestamp lies outside the recorded crop boundary.
- **Low word score:** reports each word with alignment_score below 0.50 by default. The score is a model diagnostic, not a calibrated probability; one low-scoring word does not automatically invalidate the utterance.
- **Structural issues:** reports missing/invalid windows, malformed word intervals, missing timestamps from a partial alignment, and cross-utterance word-overlap flags.

Thresholds are configurable. They are review heuristics, not acceptance criteria.

## Run

From the repository root, use the existing Python environment that can run SupraVoice's core package. This command does not require the WhisperX environment because it only reads JSON.

    python scripts/supravoice_alignment_qc.py --input results/alignment/fmv_0200_timing_pilot_150ms.json --output results/alignment/fmv_0200_timing_pilot_qc.json

The command writes:
- results/alignment/fmv_0200_timing_pilot_qc.json
- results/alignment/fmv_0200_timing_pilot_qc.md

Run it on Scene 3 as well:

    python scripts/supravoice_alignment_qc.py --input results/alignment/scene3_whisperx_alignment_reviewed.json --output results/alignment/scene3_whisperx_alignment_reviewed_qc.json

Optional thresholds:

    python scripts/supravoice_alignment_qc.py --input results/alignment/fmv_0200_timing_pilot_150ms.json --output results/alignment/fmv_0200_timing_pilot_qc.json --crop-edge-threshold-seconds 0.10 --low-score-threshold 0.50

## Interpretation

Review all crop-edge warnings and the exact word-level warnings. Do not automatically discard a whole utterance because one score is low. A word near a crop edge may indicate a stale/too-wide source window, but listening is required to confirm it. A clean QC report does not prove that the transcript text is correct or that every word timestamp matches ground truth.

Keep the original alignment JSON unchanged. The QC JSON/Markdown are derived diagnostics and must not be used as replacement alignment inputs.
