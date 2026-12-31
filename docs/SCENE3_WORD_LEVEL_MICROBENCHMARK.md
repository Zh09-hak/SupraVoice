# Scene 3 — blinded word-level microbenchmark

## Purpose

The five-row BASE/LARGE comparison shows model-dependent changes, but the existing manual reference contains **whole-utterance** start/end times, not individual word boundaries. It cannot tell us whether BASE or LARGE placed a particular word more accurately.

This small, independent reference subset records the audible start/end of eight selected words. It is intentionally narrow: it is a diagnostic microbenchmark, not a new full-scene annotation project and not a replacement for the existing utterance-level reference.

## Input template

Edit only:

`reference/utterance_timing/scene3_word_level_microbenchmark.csv`.

The original audio is:

`samples/fmv_0391_channel03.wav`

It is 48 kHz mono, and the timestamps in the CSV use the original audio timeline in seconds.

## Selected words

| Annotation | Line | Word | Search window |
|---|---|---|---:|
| WB001 | L010 | `What` | 36.450–36.900 s |
| WB002 | L018 | `trust` | 62.700–63.450 s |
| WB003 | L018 | `these` | 62.950–63.650 s |
| WB004 | L018 | `two.` | 63.300–63.800 s |
| WB005 | L019 | `Then,` | 63.250–63.700 s |
| WB006 | L019 | `the` | 63.600–63.900 s |
| WB007 | L046 | `Hold` | 157.450–157.750 s |
| WB008 | L052 | `thing` | 176.150–176.600 s |

The search windows are only places to inspect in the original audio. They are not suggested word boundaries and must not be copied as timestamps.

## Annotation procedure

1. Open the original WAV in Audacity (or another waveform/spectrogram editor that preserves the source timebase).
2. Navigate to the search window for each annotation. Zoom in enough to see the waveform and, if useful, the spectrogram. Listen to the phrase at normal speed more than once.
3. Do not consult the BASE/LARGE word timestamps while placing the manual boundaries. This reduces anchoring to a model's prediction.
4. Enter the first audible moment belonging to the target word in `manual_word_start_seconds`, and the last audible moment belonging to it in `manual_word_end_seconds`.
5. Record timestamps to the nearest 0.01 s. Do not invent millisecond precision that the audio does not support.
6. Set `lexical_status` to one of:
   - `heard` — the word is clearly audible.
   - `uncertain` — the word may be present, but you cannot confidently separate it from the audio.
   - `not_audible` — after listening carefully, you do not hear the word.
7. Set `boundary_confidence` to `high`, `medium`, or `low`. Add a short explanation in `notes` only when a boundary is ambiguous.

## Important rules

- Do not infer a word from subtitles or the supplied transcript alone. The `lexical_status` field is separate from timing.
- If the word's presence is uncertain, use `uncertain` and leave its manual start/end blank. Do not force an alignment target.
- If the word is clearly not audible, use `not_audible` and leave its manual start/end blank.
- The L018/L019 utterances are known to overlap in real speech. Individual word intervals may therefore overlap. Do not move one word artificially to make the intervals non-overlapping.
- If coarticulation makes a precise boundary impossible, mark lower confidence rather than manufacturing a clean boundary.
- Do not change the existing whole-utterance annotations, transcript, speaker assignments, overlap review, BASE/LARGE outputs, or production timestamps.

## Return

Commit only the completed:

`reference/utterance_timing/scene3_word_level_microbenchmark.csv`.

After it is committed, compare both BASE and LARGE against these independent manually reviewed word intervals. Keep this small subset separate from the existing whole-utterance benchmark.
