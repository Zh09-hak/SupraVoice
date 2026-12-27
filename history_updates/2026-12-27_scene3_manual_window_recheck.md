# 2026-12-27 — Scene 3 manual-window recheck and cross-scene pilot

## Manual-window recheck completed

The owner ran the two-line Scene 3 diagnostic using manually verified utterance intervals and the standard 0.15 s padding. Artifact: `results/alignment/scene3_manual_window_150ms.json`.

- L029: 2.902? No — the relevant manual interval begins at 94.950 s; aligned `Now` begins at 94.961 s (+11 ms). The aligned-word envelope ends at 99.419 s versus the manual end at 99.650 s (-231 ms).
- L041: manual start 140.750 s; aligned `So,` begins at 140.741 s (-9 ms). The aligned-word envelope ends at 143.998 s versus the manual end at 144.150 s (-152 ms).
- Summary: 2 aligned, 0 partial, 0 unaligned, 0 errors, 0 cross-utterance word-overlap regions.
- L029 token `we're` has a diagnostic alignment score of 0.042. This score is not a calibrated probability; retain it as a focused low-score review flag rather than treating every word timestamp as verified.

The result supports the stale-crop-window explanation for the large onset errors in L029/L041. It does not justify 2 s global padding: the original source-window starts were late because the corrected leading words were added without updating those windows. The controlled recheck uses manual reference windows, so it is not an independent boundary-prediction benchmark.

## Next experiment

A 15-utterance pilot is prepared for the independently transcribed Mafia III recording `fmv_0200_channel03_full.wav`. Input windows come from ASR/VAD source-segment windows; manual start/end references are intentionally blank and must be timed by listening, independently of the old WhisperX candidate timestamps. See `docs/FMV_0200_UTTERANCE_TIMING_PILOT.md`.
