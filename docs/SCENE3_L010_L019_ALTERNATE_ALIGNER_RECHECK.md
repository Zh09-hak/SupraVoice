# Scene 3 — L010/L019 alternate-aligner comparison

## Goal

Compare the BASE and LARGE alignment models on identical audio crops for the two unresolved first-token cases:

- L010: `What`, previously at 36.390–36.592 s with BASE score 0.214, 40 ms inside the 300 ms-left-context crop.
- L019: `Then,`, still pinned to the 63.200 s crop start with BASE score 0.342.

The additional-left-context test did not resolve either case. This experiment changes only the alignment model, keeping the input manifest, audio, CPU device, thread count and padding unchanged. L018 remains in the run as the unchanged comparison row for the overlapping passage.

## Input and crop windows

Reuse the exact, already-committed input manifest:

`reference/utterance_timing/scene3_l010_l019_left_context_recheck_input.csv`.

With standard 0.15 s padding, the expected crops remain:

| Line | Input manifest interval | Crop |
|---|---:|---:|
| L010 | 36.500–38.300 s | 36.350–38.450 s |
| L018 | 61.300–63.900 s | 61.150–64.050 s |
| L019 | 63.350–64.550 s | 63.200–64.700 s |

Do not edit the input CSV.

## Run

Use the dedicated Python 3.13 WhisperX environment from the repository root:

~~~powershell
.\\.venv-whisperx\\Scripts\\python.exe scripts\\supravoice_force_align.py --audio samples\\fmv_0391_channel03.wav --input reference\\utterance_timing\\scene3_l010_l019_left_context_recheck_input.csv --output results\\alignment\\scene3_l010_l019_alternate_aligner_large_lv60k.json --language en --device cpu --model-name WAV2VEC2_ASR_LARGE_LV60K_960H --threads 4 --padding-seconds 0.15
~~~

## Compare

Compare the LARGE output with:

- BASE, same 300 ms-left-context crops: `results/alignment/scene3_l010_l019_left_context_recheck_300ms.json`.
- BASE, prior 150 ms manual-window crops: `results/alignment/scene3_qc_selective_retry_manual_windows_150ms.json`.
- Original full-scene baseline: `results/alignment/scene3_whisperx_alignment_reviewed.json`.

Record each model's first-token start/end and score, final word-envelope interval, unaligned/error counts, and word-overlap candidates. Keep in mind that model scores are diagnostics, not calibrated probabilities, and the reference times are whole-utterance boundaries rather than word-level gold.

## Preserve

- Do not change the input CSV, transcripts, whole-utterance annotations, speaker assignments, overlap review, baseline JSONs or production timestamps.
- Preserve the owner-confirmed real L018/L019 speech overlap and the owner-confirmed L019/L020 no-overlap decision.
- Treat the exact L018/L019 word-pair intersections as unreviewed model candidates only.
- Commit only `results/alignment/scene3_l010_l019_alternate_aligner_large_lv60k.json`.
