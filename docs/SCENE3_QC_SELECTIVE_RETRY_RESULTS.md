# Scene 3 — selective QC manual-window recheck results

## Run and provenance

The owner ran the prepared five-row diagnostic using WhisperX `WAV2VEC2_ASR_BASE_960H` on CPU with 0.15 s padding.

- Input: `reference/utterance_timing/scene3_qc_selective_retry_manual_window_input.csv`.
- Output: `results/alignment/scene3_qc_selective_retry_manual_windows_150ms.json`.
- Baseline: `results/alignment/scene3_whisperx_alignment_reviewed.json`.
- Whole-utterance reference: `reference/utterance_timing/scene3_utterance_timing_annotations.csv`.
- Commit: [`2452a2a`](https://github.com/Zh09-hak/SupraVoice/commit/2452a2adb74b523a59001854201723c0fbe09037).

The diagnostic returned 5/5 aligned records, 0 partial, 0 unaligned, 0 errors, and 4 cross-utterance word-overlap candidates. These are technical processing counts, not proof of lexical or word-boundary accuracy. The GitHub Actions `Python core tests` workflow completed successfully in run [`52952956015`](https://github.com/Zh09-hak/SupraVoice/actions/runs/52952956015).

## Utterance-envelope comparison

Errors below are the aligned word-envelope start/end minus the owner's verified **whole-utterance** reference start/end. Negative values mean early; positive values mean late. These are not word-level ground-truth errors.

| Line | Verified whole-utterance interval | Original full-scene error (start/end) | New manual-window error (start/end) | Interpretation |
|---|---:|---:|---:|---|
| L010 | 36.650–38.300 s | −230 / −222 ms | −150 / −232 ms | Start improved 80 ms, end worsened 10 ms. First `What` remains pinned to the crop start at 36.500 s with score 0.000. |
| L018 | 61.300–63.900 s | −48 / −550 ms | −49 / −213 ms | Same result as the previous controlled manual-window run; included as the paired context for L019. |
| L019 | 63.500–64.550 s | −248 / −20 ms | −150 / −11 ms | Start improved 98 ms and end 9 ms. First `Then,` remains at the crop start (63.350 s), score 0.468. |
| L046 | 157.550–161.000 s | +240 / −191 ms | −10 / −191 ms | Start improved by 250 ms; first `Hold` score remains low at 0.314. End is still 191 ms before the whole-utterance reference. |
| L052 | 175.850–176.600 s | −22 / −240 ms | −29 / −173 ms | End improved 67 ms. Final `thing` score is 0.244, although it is about 323 ms before the right crop edge. |

## Findings

### Useful improvements

- **L046:** the stale source-window onset was the clear problem. The manual-window run moved the aligned start from 157.790 s to 157.540 s, bringing it within 10 ms of the whole-utterance reference start. Do not interpret this as word-level validation of `Hold`; its score is still low.
- **L019:** the whole-utterance crop moved the envelope start 98 ms later and the end 9 ms later relative to the reference. Its first word is still on the crop boundary, making it a candidate for one focused left-context test.
- **L052:** the ending moved 67 ms closer, but the final word is not near the audio crop edge. Wider padding is not justified from this result alone; the gap between the last word and whole-utterance end may include a tail or other non-word audio.

### Unresolved L010 onset

The first token `What` is still assigned 36.500–36.580 s with score 0.000, exactly at the crop start (36.500 s). This is 150 ms before the whole-utterance reference start and earlier than the owner's approximate listening observation of about 36.70 s for the word onset.

The utterance reference start is not a word-level boundary. Keep the owner's approximate word-onset observation separate; do not alter the reference, remove the word, or conclude from the score alone that it was not spoken. Test only whether adding left context moves the token away from the crop edge.

### L018/L019 overlap candidates

The new JSON reports four candidate word intersections between L018 and L019:

| Candidate interval | Duration | Pair |
|---|---:|---|
| 63.350–63.385 s | 35 ms | L018 `trust` / L019 `Then,` |
| 63.406–63.551 s | 145 ms | L019 `Then,` / L018 `these` |
| 63.587–63.652 s | 65 ms | L019 `get` / L018 `two.` |
| 63.672–63.687 s | 15 ms | L018 `two.` / L019 `the` |

These remain `unreviewed_candidate` aligner intersections. The owner has already confirmed that the L018/L019 passage contains real speech overlap. Preserve that verdict. The word-pair candidates do not independently prove that these exact word pairs overlap in the audio, and must not overwrite `scene3_word_overlap_review.json` or any prior listening decision.

## Decision

1. Keep the five-row output as a diagnostic artifact only; do not copy its timestamps into production.
2. Do not increase global padding.
3. Run one isolated left-context diagnostic for L010 and L019, including unchanged L018 as the overlap-comparison row. The prepared input and instructions are:
   - `reference/utterance_timing/scene3_l010_l019_left_context_recheck_input.csv`
   - `docs/SCENE3_L010_L019_LEFT_CONTEXT_RECHECK.md`
4. Do not repeat listening for the already-confirmed L018/L019 overlap, and preserve the separate L019/L020 no-overlap decision.
5. Keep L005 `It's` unresolved and potentially very quiet; this five-row experiment provides no new evidence about it.

The manual windows are based on whole-utterance boundaries, so this remains a controlled crop/alignment diagnostic, not an independent benchmark of word-level timing.
