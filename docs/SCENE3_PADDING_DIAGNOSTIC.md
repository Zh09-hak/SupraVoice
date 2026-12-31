# Scene 3 — targeted 2-second padding diagnostic

## Why this exists

The 49-utterance reference is complete. Seven utterances have an absolute aligned-envelope boundary deviation of at least 250 ms. Two of the largest onset deviations (L029 and L041) contain corrected leading words that were absent from the original transcript while their original crop windows remained unchanged.

This diagnostic tests whether the standard 150 ms crop padding is too narrow. It does not change transcript content, canonical timestamps, the existing full-scene alignment, or the reference annotations.

## Run on the project PC

From the repository root in the same Python environment used for the prior WhisperX alignment:

~~~powershell
python scripts\supravoice_force_align.py --audio samples\fmv_0391_channel03.wav --input reference\utterance_timing\scene3_outlier_realign_input.csv --output results\alignment\scene3_outlier_padding_2s.json --language en --device cpu --model-name WAV2VEC2_ASR_BASE_960H --padding-seconds 2.0
~~~

The input contains only seven reviewed line IDs: L041, L029, L018, L020, L080, L084, and L037. Their start/end windows and corrected text are copied from the current corrected dialogue CSV. Only crop padding changes, from the original 0.15 s to 2.0 s.

## What to compare

For each line compare:
- the earliest aligned word start and latest aligned word end from the new JSON;
- the same boundaries from `scene3_whisperx_alignment_reviewed.json`;
- the manually recorded utterance interval in `scene3_utterance_timing_annotations.csv`.

Pay particular attention to L029 and L041. If the larger crop moves the first word toward the manual start and improves its alignment score, that supports a crop-boundary explanation. If it does not, the discrepancy may be transcript timing, manual-reference uncertainty, or an alignment-model limitation.

A wider crop can contain nearby speech from another utterance. Therefore, inspect the actual word sequence and listen to the context before accepting any changed timestamp. Do not automatically replace full-scene timestamps based on this diagnostic.

This is a seven-line experiment, not a full-scene rerun.
