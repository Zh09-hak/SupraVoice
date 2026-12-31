# WhisperX forced alignment

## Purpose and boundaries

Forced alignment places an already-known transcript onto the audio timeline. It does not recognize speech, repair an ASR transcript, translate, diarize, or identify a character. Use text that has already been checked or corrected. If the transcript is wrong, alignment may still find plausible but misleading timestamps.

The implementation consists of:

- supravoice/adapters/whisperx.py — optional live alignment adapter implementing the shared AlignmentAdapter contract.
- supravoice/adapters/factory.py — create_alignment_adapter("whisperx", ...).
- scripts/supravoice_force_align.py — batch CLI for the existing dub-script CSV and JSON utterance manifests.
- supravoice/adapters/word_sources.py — existing WhisperXAlignmentLoader, which reads the JSON produced by the CLI.

The CLI preserves stable line IDs, original line text, original line windows, word timestamps, per-word alignment scores, unaligned words, overlap flags, and summary counts. Its JSON is compatible with the existing WhisperXAlignmentLoader.

## Python environment

WhisperX 3.8.x requires Python below 3.14. Keep the project's current Python 3.14 Sherpa-ONNX environment unchanged. Create a separate Python 3.13 environment on Windows:

~~~powershell
cd C:\SupraVoice_Benchmark
py -3.13 -m venv .venv-whisperx
.\.venv-whisperx\Scripts\Activate.ps1
python --version
python -m pip install --upgrade pip
python -m pip install -e ".[alignment]"
~~~

The alignment dependency is optional. Installing the base project or running Parakeet/ERes2Net does not install or import WhisperX.

For the first run, allow the selected language's alignment model and the required NLTK sentence tokenizer data to be downloaded and cached. The default device is CPU. Do not specify cuda on the Windows/Radeon machine unless the installed PyTorch build actually exposes a compatible CUDA device; this project does not assume AMD GPU acceleration for WhisperX.

## Input manifest

The default CSV columns match the output of scripts/supravoice_dub_script.py:

| Column | Required | Meaning |
|---|---|---|
| line_id | yes | Stable utterance ID |
| start | yes | Start on the extracted-audio timeline, in seconds |
| end | yes | End on the same timeline |
| text | yes | Transcript to align |
| group | no | Existing anonymous speaker group, preserved only as input metadata |
| character | no | Existing human-reviewed character label, preserved only as input metadata |
| low_confidence | no | Existing review flag |

A JSON input may be an array of objects or an object with an utterances/segments array. Each item must contain line_id, start, end, and text.

Do not align unreviewed ASR text and then treat the output as transcript correction. Correct the text first; then align the reviewed string. Do not use the speaker catalog or speaker labels as an input to this adapter.

## First pilot: existing Scene 3

Start with ten rows. This is an integration and listening pilot, not a benchmark:

~~~powershell
python scripts\supravoice_force_align.py --audio samples\fmv_0391_channel03.wav --input results\dub\scene3_dub_script.csv --output results\alignment\scene3_whisperx_alignment_pilot.json --language en --device cpu --threads 4 --limit 10
~~~

Review the generated JSON. For several utterances, compare each word boundary with the waveform and listen to the source. Check:

- word starts/ends fall inside the spoken word, not on the whole sentence;
- adjacent words do not receive implausible durations or reversed order;
- proper names, contractions, numbers, profanity, and clipped speech are handled as expected;
- words listed under unaligned_words are not silently mistaken for successful timings;
- rows flagged overlap_detected are treated as lower-confidence timing cases.

If the pilot looks acceptable, run the full CSV:

~~~powershell
python scripts\supravoice_force_align.py --audio samples\fmv_0391_channel03.wav --input results\dub\scene3_dub_script.csv --output results\alignment\scene3_whisperx_alignment.json --language en --device cpu --threads 4
~~~

Use --config project.json instead of --audio/--language when the project profile points to the correct source media and source language. The CLI accepts --channel/--downmix and --audio-stream-index for explicit audio selection. It resamples the decoded source to 16 kHz for WhisperX.

For a fast diagnostic, --limit N processes only the first N rows. The input IDs must be unique, and all segment windows must be within the decoded source duration.

## Output schema and downstream use

The output file contains:

- model and backend identity, language, device, and sample rate;
- audio source basename, decode/channel/resampling metadata, and timebase note;
- aligned_records with line_id, source_text, source_start/source_end, words, unaligned_words, source-window overlap_detected, cross-utterance word_overlap_detected, and per-row status;
- top-level word_overlap_regions with the intersecting word pair, overlap interval/duration, and an unreviewed_candidate status;
- summary counts for aligned, partial, unaligned, skipped events, empty rows, and errors.

Each aligned word contains word, start, end, and optional alignment_score. The score is the aligner's diagnostic value; it is not a probability and is not calibrated confidence.

Status meanings:

- aligned — timestamped word records were returned and no words were reported as unaligned;
- partial — some words have timestamps and some do not;
- unaligned — the line produced no timestamped words;
- skipped_event — the row is explicitly a non-speech event;
- skipped_empty — the transcript text is empty;
- error — alignment raised an error for that row.

The timestamps use the same timebase as the input manifest. When media decoding reports a non-zero timeline_offset_seconds (for example, an FFmpeg stream start time plus a configured manual offset), the CLI subtracts that offset before slicing the zero-based waveform and adds it back to aligned word/window timestamps. Keep the original dub-script CSV and the alignment JSON as separate artifacts.

The JSON can be loaded by the existing scan pipeline using its current alignment input:

~~~powershell
python scripts\supravoice_dub_script.py scan --help
~~~

Use the resulting --alignment JSON option together with the same source audio, speaker embedding model, and project/scene settings used for the original scan. The loader drops event-only records and passes timestamped words into the existing segmentation stage.

## Important limitations

- A forced aligner assumes the supplied words are present in the selected audio window. It is not a truth detector.
- WhisperX uses language-specific alignment models. Select the source language, not the target dubbing language.
- Unknown spellings, names, digits, symbols, very short speech, music, and overlapping voices may remain unaligned or receive weak boundaries.
- overlap_detected refers to overlapping input utterance windows. Independently, word_overlap_detected and top-level word_overlap_regions report intersections between word timestamps from different utterances, even when their input line windows do not overlap. These are review candidates, not proof of simultaneous speech; do not automatically alter or de-overlap their timestamps.
- Alignment scores are not calibrated probabilities.
- The current tests mock WhisperX. GitHub Actions validates imports, manifest parsing, CLI help, and adapter result conversion without downloading weights. A real model pilot must still be run and listened to locally before using the output downstream.
