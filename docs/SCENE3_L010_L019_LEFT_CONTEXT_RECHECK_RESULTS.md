# Scene 3 — L010/L019 isolated left-context recheck results

## Run and provenance

The owner ran the prepared three-row diagnostic with WhisperX `WAV2VEC2_ASR_BASE_960H` on CPU and the standard 0.15 s padding.

- Input: `reference/utterance_timing/scene3_l010_l019_left_context_recheck_input.csv`.
- Output: `results/alignment/scene3_l010_l019_left_context_recheck_300ms.json`.
- Instruction: `docs/SCENE3_L010_L019_LEFT_CONTEXT_RECHECK.md`.
- Baseline: `results/alignment/scene3_whisperx_alignment_reviewed.json`.
- Previous comparison: `results/alignment/scene3_qc_selective_retry_manual_windows_150ms.json`.
- Whole-utterance reference: `reference/utterance_timing/scene3_utterance_timing_annotations.csv`.
- Owner output commit: [`977a78d`](https://github.com/Zh09-hak/SupraVoice/commit/977a78db2cec6788bccdef1c5038656ac010ba86).
- GitHub Actions: [Python core tests run `52954357118`](https://github.com/Zh09-hak/SupraVoice/actions/runs/52954357118), completed successfully.

The run returned 3/3 aligned records, 0 partial, 0 unaligned, and 0 errors. It also reported three cross-utterance word-intersection candidates. These are processing counts and diagnostic intersections, not proof of transcript or word-boundary correctness.

## Word-envelope comparison

Errors below are aligned word-envelope start/end minus the verified **whole-utterance** reference interval. They are not word-level ground-truth errors.

| Line | Whole-utterance reference | Previous manual-window envelope | New left-context envelope | New start/end error |
|---|---:|---:|---:|---:|
| L010 | 36.650–38.300 s | 36.500–38.068 s | 36.390–38.127 s | −260 / −173 ms |
| L018 | 61.300–63.900 s | 61.251–63.687 s | 61.251–63.687 s | −49 / −213 ms |
| L019 | 63.500–64.550 s | 63.350–64.539 s | 63.200–64.538 s | −300 / −12 ms |

### L010 — `What`

The previous manual-window run placed `What` at 36.500–36.580 s with score 0.000, exactly at its crop start (36.500 s). With 150 ms more left context, the crop starts at 36.350 s and `What` is placed at 36.390–36.592 s with score 0.214.

This is a partial change: the token is now 40 ms inside the expanded crop and its score is nonzero. However, the timestamp moved 110 ms earlier, and the aligned word envelope begins 260 ms before the verified whole-utterance start. The owner's approximate listening observation of the `What` onset around 36.70 s remains a separate, approximate word-onset observation, not a word-level gold boundary. The new output does not resolve the token's true onset.

### L019 — `Then,`

The previous manual-window run placed `Then,` at 63.350 s, exactly at the crop start, with score 0.468. After adding 150 ms of left context, the crop starts at 63.200 s and `Then,` moves to exactly 63.200 s, now with score 0.342.

The timestamp therefore followed the crop boundary by exactly 150 ms rather than remaining stable in the audio timeline. This is strong evidence of continued crop-edge sensitivity in this test. It does not establish the actual spoken-word onset or prove that the token is absent.

### L018 control

L018's word timestamps and scores are unchanged from the previous paired run. This confirms that the control row was reproduced consistently. Its aligned word envelope still ends 213 ms before the verified whole-utterance end; this remains an utterance-envelope difference, not a claim that the final word boundary is 213 ms wrong.

## L018/L019 intersections

The new JSON reports three unreviewed candidates:

| Candidate interval | Duration | Aligner word pair |
|---|---:|---|
| 63.200–63.385 s | 185 ms | L018 `trust` / L019 `Then,` |
| 63.423–63.545 s | 122 ms | L018 `these` / L019 `get` |
| 63.686–63.687 s | 1 ms | L018 `two.` / L019 `the` |

The owner has already confirmed real speech overlap between L018 and L019. Preserve that listening verdict. These model-generated word-pair intersections remain unreviewed candidates and must not replace the owner's overlap decision or be written into the canonical overlap review as confirmed word boundaries. Preserve the separate owner-confirmed L019/L020 no-overlap verdict.

## Decision

1. Keep this JSON as a non-destructive diagnostic artifact. Do not promote its timestamps to production.
2. Do not increase global/default padding. L019's first token followed the expanded crop boundary, and the L010 result remains unresolved.
3. The next controlled experiment changes only the alignment model: reuse the exact same three-row input manifest, audio, transcript, CPU device, and 0.15 s padding with `WAV2VEC2_ASR_LARGE_LV60K_960H`. This will test whether the first-token behavior is specific to the BASE model. Scores from different models are not directly calibrated and should not be compared as probabilities.
4. Preserve all source manifests, whole-utterance references, original alignment JSON, overlap decisions, speaker assignments, and production timestamps.

No transcript, speaker assignment, reference annotation, overlap verdict, or production timestamp was changed in this diagnostic.
