# Local runtime validation

The core CI suite uses synthetic audio and mock models. It verifies the reusable logic, but it cannot prove that the local ONNX files load correctly or that Sherpa runs on a real game recording. Run this check on the PC that contains the game audio and downloaded models.

## 1. Make sure the project profile points to the downloaded files

The standard model downloader places the Parakeet files under:

- \`models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/\`
- \`models/sherpa/3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx\`

The example project profile now uses those same paths. Keep your own \`project.json\` paths consistent with wherever you actually store the models.

## 2. Install the optional runtime and validate the profile

From the repository root, in the same Python environment used by the project:

\`\`\`powershell
python -m pip install -e ".[sherpa]"
python scripts/supravoice_validate_project.py --config path\to\project.json --check-media
\`\`\`

The model files are local and are not committed to Git.

## 3. Run a bounded real-model check

\`\`\`powershell
python scripts/supravoice_runtime_check.py --config path\to\project.json --asr-seconds 24
\`\`\`

The checker decodes the configured game-audio source using the profile's stream/channel policy, runs Parakeet on up to 24 seconds, initializes the configured speaker-embedding model, and automatically tests one sufficiently long ASR utterance when one is found. It writes \`output/runtime_check.json\` (or the path passed through \`--report\`).

The ASR interval defaults to the beginning of the source. When the beginning contains a menu, soundtrack, or silence, move the window to a dialogue passage:

\`\`\`powershell
python scripts/supravoice_runtime_check.py --config path\to\project.json --asr-start-seconds 45 --asr-seconds 24
\`\`\`

To force an embedding inference on a known speech interval, use its timestamps on the original source-media timeline:

\`\`\`powershell
python scripts/supravoice_runtime_check.py --config path\to\project.json --asr-start-seconds 45 --asr-seconds 24 --embedding-start 47.2 --embedding-end 51.8
\`\`\`

## 4. Interpret the result

- \`passed\`: media, ASR inference, embedding model loading, and embedding inference succeeded.
- \`passed_with_warnings\`: core model checks passed, but ASR returned no words or no suitable speech interval was found for the embedding inference. Choose a dialogue-heavy interval and rerun.
- \`failed\`: a required file, decoder, model, adapter, output dimension, or runtime operation failed. The JSON report includes the stage and error text.

Do not enroll speakers or calibrate registry thresholds based only on this smoke test. The next validation is the complete scene scan, followed by manual listening and review of the dialogue and speaker-group CSV files.
