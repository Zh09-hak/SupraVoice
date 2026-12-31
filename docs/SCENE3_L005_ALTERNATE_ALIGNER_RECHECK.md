# Scene 3 — L005 alternate alignment-model recheck

## Purpose

The 300 ms left-context test moved the first token `It's` 161 ms away from the crop boundary, but its alignment score remained 0.000. This indicates that crop-edge proximity alone does not explain the low score.

The next test changes **only the alignment model**. It reuses the exact same L005 input CSV, transcript, input window, audio, CPU device and 0.15 s padding. The model is changed from `WAV2VEC2_ASR_BASE_960H` to WhisperX's documented larger English checkpoint, `WAV2VEC2_ASR_LARGE_LV60K_960H`.

WhisperX lists this checkpoint as an English alignment option and notes that a larger alignment model is not necessarily a meaningful improvement. This is a comparison, not a promise of better results.

## Run

From the repository root, using the dedicated Python 3.13 WhisperX environment:

~~~powershell
.\.venv-whisperx\Scripts\python.exe scripts\supravoice_force_align.py --audio samples\fmv_0391_channel03.wav --input reference\utterance_timing\scene3_l005_left_context_recheck_input.csv --output results\alignment\scene3_l005_alternate_aligner_large_lv60k.json --language en --device cpu --model-name WAV2VEC2_ASR_LARGE_LV60K_960H --threads 4 --padding-seconds 0.15
~~~

The first run may need to obtain the checkpoint if it is not already cached locally. Keep the run on CPU, as with the existing benchmark.

## Compare

Compare the new output with:

- Original full-scene L005: word envelope 26.402–28.460 s; first token score 0.098.
- Manual-window 150 ms recheck: 26.400–28.810 s; first token score 0.000.
- Left-context 300 ms recheck: 26.411–28.648 s; first token score 0.000; final token score 0.145.
- Verified whole-utterance interval: 26.550–28.700 s.

Focus on the first-token timestamp and score, the complete word envelope, the final token, missing words, and any malformed intervals. Scores from two different models should not be interpreted as directly calibrated probabilities; compare their placement and behavior, not score magnitude alone.

## Safety

Commit only:

- `results/alignment/scene3_l005_alternate_aligner_large_lv60k.json`

Do not modify the input CSV, verified annotation reference, original full-scene alignment, earlier diagnostic outputs, speaker assignments, overlap decisions, or production timestamps. Do not change global/default padding.
