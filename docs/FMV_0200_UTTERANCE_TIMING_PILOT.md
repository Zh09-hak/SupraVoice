# Mafia III fmv_0200 — 15-utterance timing pilot

## Goal

Test whether the Scene 3 utterance-timing behavior transfers to a different Mafia III recording. This pilot uses 15 single-speaker utterances from `fmv_0200_channel03_full.wav`, spread across the scene and across short, medium, and long turns.

This is an engineering pilot, not a statistically conclusive benchmark. The manual start/end intervals must be recorded independently from the existing candidate alignment.

## Files

- Input manifest: `reference/utterance_timing/fmv_0200_timing_pilot_input.csv`.
- Manual reference template: `reference/utterance_timing/fmv_0200_utterance_timing_annotations.csv`.
- Source audio: `samples/fmv_0200_channel03_full.wav` (channel 3 is already extracted in this mono file).

The input manifest's start/end values come from the earlier ASR/VAD source-segment windows (`source_start`/`source_end`), not from the manual annotation and not from the old aligned-word envelope. Some utterances combine more than one source segment.

The annotation template also includes `candidate_aligned_start_seconds` / `candidate_aligned_end_seconds`. These are only navigation hints from the earlier WhisperX run. **They are not ground truth and must not be copied into the manual reference columns.**

## 1. Run the 15-line alignment

Use the same dedicated Python 3.13 WhisperX environment as the Scene 3 test:

~~~powershell
.\.venv-whisperx\Scripts\python.exe scripts\supravoice_force_align.py --audio samples\fmv_0200_channel03_full.wav --input reference\utterance_timing\fmv_0200_timing_pilot_input.csv --output results\alignment\fmv_0200_timing_pilot_150ms.json --language en --device cpu --model-name WAV2VEC2_ASR_BASE_960H --threads 4 --padding-seconds 0.15
~~~

This is a targeted 15-line run, not a full-scene rerun.

## 2. Record independent manual utterance boundaries

Open the original mono WAV in an audio editor. Use the candidate time columns only to navigate close to each phrase, then listen and inspect the waveform/spectrogram as needed. Widen playback context when necessary; do not change the alignment input manifest just to fit the candidate.

For each row in `fmv_0200_utterance_timing_annotations.csv`:

1. Fill `reference_start_seconds` with the first audible speech onset of the complete utterance.
2. Fill `reference_end_seconds` with the end of the final audible word of that utterance.
3. Do not include leading/trailing silence. Internal pauses within one continuous speaker turn remain inside the utterance interval.
4. Preserve real overlap; do not move boundaries to make turns sequential.
5. Set `reference_status=verified` only after listening. Use `ambiguous` if the boundary cannot be judged confidently; leave uncertain numeric fields blank.
6. Set `reviewer=project_owner` for reviewed rows and add a short note when useful.

Record utterance boundaries only. **Do not manually time individual words.** Use seconds with millisecond precision where the editor permits; a few milliseconds of human uncertainty are expected.

## 3. Return artifacts

Commit only these two generated/edited files when ready:

- `results/alignment/fmv_0200_timing_pilot_150ms.json`
- `reference/utterance_timing/fmv_0200_utterance_timing_annotations.csv`

Do not modify the original transcript, existing candidate reference, 0200 diarization references, Scene 3 annotations, or production alignment.

## Review criteria

The review will compare aligned-word envelopes against the independently timed manual utterance intervals. It will report coverage, start/end MAE, median/P90 errors, signed bias, and tolerance rates. Source-window error will be reported separately because the source windows are ASR/VAD inputs rather than predicted boundaries.

The old `fmv_0200_channel03_reference_candidates.csv` was built using WhisperX alignment. Its `manual_verified` status concerns the transcript-to-candidate match/review; its timestamps are not independent manual timing ground truth.
