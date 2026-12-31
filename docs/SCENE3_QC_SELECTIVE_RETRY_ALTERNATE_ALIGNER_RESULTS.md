# Scene 3 — five-row BASE vs LARGE alternate-aligner comparison results

## Run and provenance

The owner ran the five-row selective manual-window batch using WhisperX `WAV2VEC2_ASR_LARGE_LV60K_960H` on CPU with 4 threads and 0.15 s padding.

- Input manifest: `reference/utterance_timing/scene3_qc_selective_retry_manual_window_input.csv`.
- BASE output: `results/alignment/scene3_qc_selective_retry_manual_windows_150ms.json`.
- LARGE output: `results/alignment/scene3_qc_selective_retry_manual_windows_large_lv60k.json`.
- Test instructions: `docs/SCENE3_QC_SELECTIVE_RETRY_ALTERNATE_ALIGNER.md`.
- Whole-utterance reference: `reference/utterance_timing/scene3_utterance_timing_annotations.csv`.
- Owner's LARGE output commit: [`5606fd0`](https://github.com/Zh09-hak/SupraVoice/commit/5606fd0e6efaf11f144f7a71ebcfaef126b6a911).

Both model runs returned 5/5 aligned records, 0 partial, 0 unaligned, and 0 errors. BASE produced four cross-utterance word-intersection candidates; LARGE produced one. These counts are technical outputs, not accuracy metrics. The exact word-pair overlap candidates are not ground truth.

## Utterance-envelope comparison

The following errors are the first/last aligned word timestamps minus the owner's verified **whole-utterance** interval. Negative means the word envelope begins before or ends before the utterance reference. These are not individual word-boundary errors.

| Line | Whole-utterance reference | BASE envelope | LARGE envelope | BASE start/end error | LARGE start/end error |
|---|---:|---:|---:|---:|---:|
| L010 | 36.650–38.300 s | 36.500–38.068 s | 36.601–38.108 s | −150 / −232 ms | −49 / −192 ms |
| L018 | 61.300–63.900 s | 61.251–63.687 s | 61.251–63.506 s | −49 / −213 ms | −49 / −394 ms |
| L019 | 63.500–64.550 s | 63.350–64.539 s | 63.390–64.539 s | −150 / −11 ms | −110 / −11 ms |
| L046 | 157.550–161.000 s | 157.540–160.809 s | 157.520–160.829 s | −10 / −191 ms | −30 / −171 ms |
| L052 | 175.850–176.600 s | 175.821–176.427 s | 175.841–176.447 s | −29 / −173 ms | −9 / −153 ms |

### L010 — `What`

- BASE: 36.500–36.580 s, score 0.000; exactly at the 36.500 s crop start.
- LARGE: 36.601–36.721 s, score 0.360; 101 ms inside the crop.

The LARGE word-envelope start is 101 ms closer to the whole-utterance reference and its word placement is no longer pinned to the crop boundary. This supports LARGE as a useful candidate for this specific onset problem. It does not prove the exact word start. The same LARGE run also changes the following tokens and leaves `me?` with a low score of 0.100.

### L018 — the paired overlap-context row

The first aligned word starts at 61.251 s for both models. The final aligned word ends at:
- BASE: 63.687 s.
- LARGE: 63.506 s.

The LARGE word envelope ends 181 ms earlier than BASE. The biggest shifts are in the last three words:
- `trust`: 63.063–63.385 s → 62.801–63.023 s (start −262 ms).
- `these`: 63.406–63.567 s → 63.043–63.385 s (start −363 ms).
- `two.`: 63.587–63.687 s → 63.406–63.506 s (start −181 ms).

These are substantial model disagreements, but the reference contains only whole-utterance boundaries. We cannot say which word placements are correct. Preserve the owner's confirmed real L018/L019 utterance overlap; this comparison must not be used to re-evaluate that already-reviewed decision.

### L019 — `Then, get the fuck out then.`

The envelope start improves by 40 ms (63.350 → 63.390 s), while the end is unchanged at 64.539 s. The first token is only 40 ms inside the crop and its score drops from 0.468 to 0.383. The word `the` is especially weak: 0.152 with BASE and 0.086 with LARGE.

LARGE has not resolved the beginning of this line. Preserve the owner's confirmed real overlap with L018 and the separate confirmed no-overlap decision between L019 and L020. Exact word-pair overlap candidates remain unreviewed.

### L046 — `Hold`

The first token's score improves from 0.314 to 0.442, while its start moves 20 ms earlier (157.540 → 157.520 s). The word remains below the project's diagnostic 0.50 threshold. The full envelope moves 20 ms earlier at the start and 20 ms later at the end. This is mixed, modest movement rather than a clear model win.

### L052 — `One last thing`

The final word `thing` has the same start at 176.245 s, but its end moves from 176.427 to 176.447 s. Its score rises from 0.244 to 0.535, crossing the heuristic 0.50 review threshold.

The word is still about 303 ms before the crop end in the LARGE output, so this is not a simple crop-edge case. It is a promising score/placement change for this word, but it remains a model diagnostic rather than proof of word-boundary correctness.

## Low-score counts

Using the existing diagnostic threshold strictly below 0.50:

| Line | BASE | LARGE |
|---|---:|---:|
| L010 | 2/9 | 3/9 |
| L018 | 2/11 | 2/11 |
| L019 | 3/6 | 3/6 |
| L046 | 1/12 | 1/12 |
| L052 | 1/3 | 1/3 |
| **Total** | **9/41** | **10/41** |

The total count is slightly higher for LARGE. This reinforces that the larger model is not uniformly better, and the scores should not be treated as calibrated probabilities.

## Cross-utterance word-intersection candidates

- BASE reported four L018/L019 candidates (35, 145, 65, and 15 ms).
- LARGE reported one candidate: L019 `Then,` / L018 `two.`, 100 ms.

The changing word-pair candidates demonstrate that these are model-dependent hints. They are not confirmed word-level overlaps. Preserve the already owner-confirmed real speech overlap between utterances L018/L019 and the separately owner-confirmed no-overlap between L019/L020. Do not edit the canonical overlap review.

## Decision

1. Keep the LARGE JSON as a separate diagnostic artifact. Do not promote any timestamps to production.
2. Keep `WAV2VEC2_ASR_BASE_960H` as the current default. Five utterances do not justify a global model switch.
3. Do not increase global padding. The L052 change occurred away from the crop edge, while the other lines show mixed model-dependent behavior.
4. The next useful step is a small, independently annotated **word-level** reference subset for the disputed tokens. Existing manual references are whole-utterance intervals, not word-level gold. A compact, blinded annotation template is prepared in `reference/utterance_timing/scene3_word_level_microbenchmark.csv`, with instructions in `docs/SCENE3_WORD_LEVEL_MICROBENCHMARK.md`.
5. Preserve all source manifests, transcript text, whole-utterance annotations, prior results, owner-confirmed overlap decisions, speaker assignments, and production timestamps.

No transcript, speaker assignment, whole-utterance reference, canonical overlap verdict, or production timestamp was changed.
