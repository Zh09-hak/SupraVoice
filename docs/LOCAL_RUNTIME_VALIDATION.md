# Local runtime validation

The core CI suite uses synthetic audio and mock models. It verifies reusable logic, but it cannot prove that local ONNX files load correctly or that Sherpa runs on real game audio. This procedure exercises the configured media and model adapters on the project owner's machine.

## 1. Configure local model paths

The standard downloader places the Parakeet files under:

- \`models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/\`
- \`models/sherpa/3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx\`

The example project profile uses these paths. Keep your own \`project.json\` paths consistent with the actual model locations. Model files and source game audio remain local and are not committed to Git.

## 2. Install the optional runtime and validate the profile

From the repository root, in the same Python environment used by the project:

\`\`\`powershell
python -m pip install -e ".[sherpa]"
python scripts/supravoice_validate_project.py --config path\to\project.json --check-media
\`\`\`

## 3. Run a bounded real-model check

\`\`\`powershell
python scripts/supravoice_runtime_check.py --config path\to\project.json --asr-seconds 24
\`\`\`

The checker decodes the configured game-audio source using the profile's stream/channel policy, runs the configured word source on up to 24 seconds, initializes the speaker-embedding model, and tests one sufficiently long detected utterance when possible. It writes \`output/runtime_check.json\` (or the path passed through \`--report\`).

The ASR interval defaults to the beginning of the source. When the beginning contains a menu, soundtrack, or silence, move the window to a dialogue passage:

\`\`\`powershell
python scripts/supravoice_runtime_check.py --config path\to\project.json --asr-start-seconds 45 --asr-seconds 24
\`\`\`

To force an embedding inference on a known speech interval, use its timestamps on the original source-media timeline:

\`\`\`powershell
python scripts/supravoice_runtime_check.py --config path\to\project.json --asr-start-seconds 45 --asr-seconds 24 --embedding-start 47.2 --embedding-end 51.8
\`\`\`

## 4. Interpret the result

- \`passed\`: media, ASR inference, speaker-embedding model loading, and embedding inference succeeded.
- \`passed_with_warnings\`: the selected models ran, but ASR returned no words or no suitable speech interval was found for embedding inference. Choose a dialogue-heavy interval and rerun.
- \`failed\`: a required file, decoder, model, adapter, output dimension, or runtime operation failed. The JSON report includes stage details and error text.

A successful smoke test is an integration check, not a model-quality benchmark. It does not establish transcript accuracy, word-boundary accuracy, diarization quality, identity-match calibration, or GPU acceleration.

## 5. Verified local baseline — 2026-12-18

A real run on Windows 11 with Python 3.14.6, NumPy 2.4.6, and Sherpa-ONNX 2.0.4 completed with status \`passed\` and no warnings or errors.

| Stage | Observed result |
|---|---|
| Media | 573.701 seconds; mono 48 kHz source resampled to mono 16 kHz |
| ASR | Parakeet TDT 0.6B v2 INT8; 24-second interval; 22 word records |
| Timing metadata | \`approximate_token_end\` — word ends are estimates, not forced alignment |
| Speaker embedding | ERes2Net; one detected 2.08-second utterance; 192 dimensions; L2 norm 1.0 |

The sanitized report is stored at \`results/runtime_validation/local_model_smoke_test_2026-12-18.json\`. The raw local \`runtime_check.json\` is intentionally not stored because it contains absolute machine paths and recognized dialogue text.

## 6. What to do next

Run a complete scene scan with \`scripts/supravoice_dub_script.py scan --config project.json\`. Review the generated dialogue CSV, groups CSV, word timestamps, and run manifest; listen to the corresponding lines and speaker groups. Do not enroll speakers or calibrate registry thresholds from the short smoke test alone.
