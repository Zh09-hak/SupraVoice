# Scene 3 — L005 alternate alignment-model results

## Run details

- Output: `results/alignment/scene3_l005_alternate_aligner_large_lv60k.json`
- Model: `WAV2VEC2_ASR_LARGE_LV60K_960H`
- Device: CPU
- Input transcript/window: same as the BASE-model left-context diagnostic.
- Commit: [`506bb07`](https://github.com/Zh09-hak/SupraVoice/commit/506bb07dd781a94bae383602b80da9cd58173e8f).

The run returned 1 aligned record, 11 word records, zero unaligned words and zero errors. Its word envelope is 26.290–28.830 s. The supplied first token `It's` was placed at 26.290–26.431 s with alignment score 0.292; the final token `that.` was placed at 28.548–28.830 s with score 0.601.

## L005 transcript audibility status

The owner listened again and reports that `It's` is not clearly audible. It may be present very quietly; the owner is not certain that it is absent. Therefore its lexical status remains **unresolved**, rather than confirmed present or confirmed absent. The supplied wording originated from subtitle-derived text, so that provenance must remain visible.

This changes the interpretation of the L005 experiments:

- Forced Alignment aligns the supplied text against audio; it does not independently verify that every supplied word was spoken.
- The BASE model's zero/low scores and the LARGE model's nonzero score do not settle whether `It's` is present. A plausible timestamp is not proof of audibility, and a low score is not proof of absence.
- Keep this token out of any claim that the transcript is audio-verified. Do not delete it from the transcript or rewrite the old results on the basis of the current listening impression.
- Keep all historical diagnostic JSONs unchanged and do not promote them to production.
- The utterance-level timing reference establishes a manually marked whole-utterance interval, not lexical correctness or a word-level boundary.

## Next step

No further isolated L005 alignment is needed now. Keep `It's` flagged as an unresolved, potentially very quiet subtitle-derived token and continue with the other QC-selected timing cases. Revisit L005 only as a focused audio-review question if later evidence makes it worthwhile. Do not silently rewrite old manifests, reference timing, original full-scene alignment, or production timestamps.