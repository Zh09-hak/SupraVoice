# Scene 3 — L010/L019 alternate alignment-model comparison results

## Run and provenance

The owner ran the prepared three-row comparison using WhisperX `WAV2VEC2_ASR_LARGE_LV60K_960H` on CPU with the same audio, transcript, input manifest, crop windows, and 0.15 s padding as the BASE-model run.

- Input: `reference/utterance_timing/scene3_l010_l019_left_context_recheck_input.csv`.
- LARGE output: `results/alignment/scene3_l010_l019_alternate_aligner_large_lv60k.json`.
- BASE output: `results/alignment/scene3_l010_l019_left_context_recheck_300ms.json`.
- Instructions: `docs/SCENE3_L010_L019_ALTERNATE_ALIGNER_RECHECK.md`.
- Whole-utterance reference: `reference/utterance_timing/scene3_utterance_timing_annotations.csv`.
- Owner output commit: [`979c7cb`](https://github.com/Zh09-hak/SupraVoice/commit/979c7cb2c6d35be4123eebe0063c84a6344ed5c5).
- GitHub Actions: [Python core tests run `52960036457`](https://github.com/Zh09-hak/SupraVoice/actions/runs/52960036457), completed successfully.

Both runs returned 3/3 aligned records, 0 partial, 0 unaligned, and 0 errors. BASE reported three word-overlap candidates; LARGE reported two. Technical `aligned` status and overlap counts are not evidence of lexical correctness or word-level ground truth.

## First-token and word-envelope comparison

The crop windows are identical for both models:
- L010: 36.350–38.450 s.
- L018: 61.150–64.050 s.
- L019: 63.200–64.700 s.

| Line | Token | BASE start–end | LARGE start–end | Interpretation |
|---|---|---:|---:|---|
| L010 | `What` | 36.390–36.592 s | 36.592–36.713 s | LARGE moves it 202 ms later and 242 ms inside the crop. |
| L019 | `Then,` | 63.200–63.403 s | 63.220–63.382 s | LARGE moves it only 20 ms inside the crop. |
| L018 | `and` | 61.251–61.351 s | 61.251–61.331 s | Start is unchanged; word duration differs. |

### L010 — `What`

BASE placed `What` at 36.390–36.592 s (score 0.214), only 40 ms after the crop start. LARGE placed it at 36.592–36.713 s (score 0.328), 242 ms after the crop start.

The complete word envelope changed from 36.390–38.127 s (BASE) to 36.592–38.107 s (LARGE). Against the verified **whole-utterance** reference 36.650–38.300 s, the envelope errors are:
- BASE: −260 ms start / −173 ms end.
- LARGE: −58 ms start / −193 ms end.

This is a notable onset-position change and makes the LARGE placement less crop-edge-bound. The LARGE `What` interval also reaches the owner's approximate listening observation of around 36.70 s, but that observation is not a precise word-level gold boundary. The first word is not independently validated by this comparison.

There is also a counter-signal: the following word `the` drops from score 0.902 with BASE to 0.286 with LARGE, while several later tokens have different scores. The larger checkpoint has not demonstrated a uniformly better alignment across the whole utterance.

### L019 — `Then,`

BASE placed `Then,` at 63.200–63.403 s, exactly at the crop start, with score 0.342. LARGE placed it at 63.220–63.382 s, 20 ms inside the crop, with score 0.259.

The full word envelope changes from 63.200–64.538 s to 63.220–64.538 s. Against the verified whole-utterance interval 63.500–64.550 s:
- BASE envelope error: −300 ms / −12 ms.
- LARGE envelope error: −280 ms / −12 ms.

This is only a small onset movement. The first token remains extremely close to the left crop edge, and the result does not resolve its true spoken onset. The score is lower in the LARGE output; scores across different checkpoints are not calibrated probabilities.

### L018 — control row and alignment stability

L018's complete word envelope changes from 61.251–63.687 s (BASE) to 61.251–63.506 s (LARGE). The end moves 181 ms earlier while the start is unchanged. Several late words shift substantially:

| Word | BASE | LARGE |
|---|---:|---:|
| `ever` | 62.620–62.962 s | 62.600–62.761 s |
| `trust` | 63.063–63.385 s | 62.801–63.023 s |
| `these` | 63.406–63.567 s | 63.043–63.385 s |
| `two.` | 63.587–63.687 s | 63.406–63.506 s |

The whole-utterance reference ends at 63.900 s, but it is not a word-level boundary. Without manually annotated word boundaries, this model disagreement cannot tell us which sequence of late-word timestamps is correct. It does show that swapping the aligner can materially change the within-utterance timing, even when every token is technically aligned.

## L018/L019 overlap candidates

BASE reported three unreviewed word intersections:
- L018 `trust` / L019 `Then,`: 185 ms.
- L018 `these` / L019 `get`: 122 ms.
- L018 `two.` / L019 `the`: 1 ms.

LARGE reported two different candidates:
- L018 `these` / L019 `Then,`: 162 ms.
- L019 `get` / L018 `two.`: 100 ms.

The exact word-pair candidates changed between models. The owner has already confirmed real speech overlap between the L018 and L019 utterances; preserve that listening verdict. Do not treat either model's exact word pairs as confirmed, and do not overwrite the canonical overlap review. Preserve the separate owner-confirmed L019/L020 no-overlap decision.

## Decision

1. Keep the LARGE JSON as a diagnostic artifact; do not promote any of its timestamps to production.
2. Do not replace the existing BASE default with LARGE on the basis of this three-utterance comparison. LARGE gives a more interior L010 `What` placement, but only a 20 ms movement for L019 and substantial timing changes in the L018 tail.
3. The next useful comparison is a five-utterance, identical-window model test using the already committed selective manual-window manifest. This will include L046 and L052, whose BASE results exposed distinct onset and interior-final-word concerns.
4. Preserve all source manifests, transcript text, whole-utterance annotations, baseline JSONs, owner-reviewed overlap decisions, speaker assignments, and production timestamps.

No transcript, speaker assignment, reference annotation, overlap verdict, or production timestamp was changed in this diagnostic.
