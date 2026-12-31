# Scene 3 — L005 alternate alignment-model results

## Run details

- Output: `results/alignment/scene3_l005_alternate_aligner_large_lv60k.json`
- Model: `WAV2VEC2_ASR_LARGE_LV60K_960H`
- Device: CPU
- Input transcript/window: same as the BASE-model left-context diagnostic.
- Commit: [`506bb07`](https://github.com/Zh09-hak/SupraVoice/commit/506bb07dd781a94bae383602b80da9cd58173e8f).

The run returned 1 aligned record, 11 word records, zero unaligned words and zero errors. Its word envelope is 26.290–28.830 s. The supplied first token `It's` was placed at 26.290–26.431 s with alignment score 0.292; the final token `that.` was placed at 28.548–28.830 s with score 0.601.

## Critical owner-confirmed transcript correction

After listening to the source, the owner confirmed that `It's` is **not audible**. It was introduced from subtitles, not heard in the recording.

This changes the interpretation of the L005 experiments:

- The supplied text was not a verbatim audio-grounded transcript at its beginning.
- Forced Alignment aligns the supplied text against audio; it does not establish that every supplied word was actually spoken.
- The LARGE model's nonzero score and plausible-looking timestamp for `It's` do not prove that the word exists. The model was asked to place a subtitle-derived word that is absent from the audio.
- Exclude this token from any assessment of alignment accuracy. Do not treat its timestamp as a valid boundary or promote this diagnostic to production.
- The utterance-level timing reference establishes a manually marked interval, not lexical correctness.

## Next step

Before any more L005 alignment, verify the exact audible wording and create a separate corrected transcript/input artifact. Preserve subtitle-derived text as provenance and keep the historical diagnostic JSONs unchanged. Do not silently rewrite old manifests, reference timing, original full-scene alignment, or production timestamps.
