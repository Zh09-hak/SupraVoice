# Scene 3 — L005 left-context recheck results

## Scope and provenance

The owner ran the isolated L005 diagnostic with the same English `WAV2VEC2_ASR_BASE_960H` alignment model and 0.15 s CLI padding, but added another 150 ms to the left-side input context.

- Input: `reference/utterance_timing/scene3_l005_left_context_recheck_input.csv`.
- Output: `results/alignment/scene3_l005_left_context_recheck_300ms.json`.
- Previous manual-window output: `results/alignment/scene3_qc_manual_window_recheck_150ms.json`.
- Baseline: `results/alignment/scene3_whisperx_alignment_reviewed.json`.
- Verified whole-utterance reference: 26.550–28.700 s.
- Commit: [`d2ab57c`](https://github.com/Zh09-hak/SupraVoice/commit/d2ab57c86d9a0da22cf3594a79086ccf6a1b2230).

The resulting audio crop is 26.250–28.850 s. This is still a diagnostic anchored to the verified manual window, not an independent timing prediction.

## Results

Boundary error is aligned word-envelope boundary minus the verified utterance boundary. Negative values are early.

| Version | Audio crop (s) | Word-envelope interval (s) | Start/end error | First token `It's` score | Last token `that.` score |
|---|---:|---:|---:|---:|---:|
| Original full-scene | original scene | 26.402–28.460 | −148 / −240 ms | 0.098 | — |
| Manual window, 150 ms context | 26.400–28.850 | 26.400–28.810 | −150 / +110 ms | 0.000 | 0.556 |
| Left-context recheck | 26.250–28.850 | 26.411–28.648 | −139 / −52 ms | 0.000 | 0.145 |

The recheck returned 1 aligned utterance, 11 word records, 0 unaligned words and 0 errors.

## Interpretation

- Adding left-side context moved `It's` 161 ms inside the recorded crop instead of leaving it at the crop boundary.
- Its alignment score nevertheless remained 0.000, and its aligned start (26.411 s) is still 139 ms earlier than the verified utterance start. The original score was 0.098. Therefore the low score is **not explained solely by the token being pinned to the crop edge**.
- The final boundary is now 52 ms early, a 188 ms improvement over the original full-scene end. However, the final word's score is low (0.145), so this is not evidence that the final token is acoustically certain.
- Alignment scores are model diagnostics, not calibrated probabilities. A zero score does not by itself prove that the timestamp is wrong, and an `aligned` status does not certify it.
- No source annotations, original alignment, previous diagnostics, speaker assignments, overlap decisions, or production timestamps were changed.

## Next controlled experiment

Keep the exact same L005 input window (26.400–28.700 s), resulting crop, transcript and CPU device, but compare a second English alignment checkpoint: `WAV2VEC2_ASR_LARGE_LV60K_960H`.

WhisperX documents this checkpoint name as an available larger English alignment option, while also cautioning that a larger alignment model is not necessarily a meaningful improvement. Treat it as a model-comparison experiment, not an assumed upgrade. Record model identity and preserve both outputs.

Instructions: `docs/SCENE3_L005_ALTERNATE_ALIGNER_RECHECK.md`.

Do not continue widening the crop, change the reference interval, or promote either diagnostic to production timestamps.
