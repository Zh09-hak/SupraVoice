#!/usr/bin/env python3
"""Run all voice-cloning variants through audio.cpp in one go (uses supravoice_tts_generate_audiocpp.py).

    python scripts\\supravoice_tts_matrix.py --cli C:\\audiocpp\\audiocpp_cli.exe --models-root C:\\audiocpp\\models

Variants without the reference transcript send only the reference audio. Why: with the English transcript, VoxCPM2
runs in "ultimate clone" mode (it continues the English recording) and CosyVoice3 in zero_shot mode, and both carry the
English accent into Russian. CosyVoice3 also gets its cross_lingual template. Confucius4-TTS does not accept a transcript.
Finished lines are skipped, so the command can be repeated after an interruption. Use --only to run some variants.

2026-12-21 fix (assistant/dev branch, based on audio.cpp model_specs of 0xShug0/audio.cpp):
- cosyvoice3_cross: do not pass --language (CosyVoice3 has no "language" request option; the previous run
  failed on every line with "unknown CosyVoice3 request option: language"). The cross_lingual template stays.
- qwen3_noref: pass --request-option x_vector_only_mode=true; without it the runtime rejects every line with
  "Qwen3 voice clone ICL mode requires reference text". If the local audio.cpp build is older and does not
  know this option, update audio.cpp first.
"""
import argparse, subprocess, sys
from pathlib import Path

MODELS = {
    "higgs": ("higgs_audio_tts", "Higgs-Audio-v3-TTS-4B-GGUF/higgs-audio-v3-tts-4b-q8_0.gguf"),
    "qwen3": ("qwen3_tts", "Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf"),
    "voxcpm2": ("voxcpm2", "VoxCPM2-GGUF/voxcpm2-q8_0.gguf"),
    "cosyvoice3": ("cosyvoice3", "CosyVoice3-GGUF/cosyvoice3-q8_0.gguf"),
    "confucius4": ("confucius4_tts", "Confucius4-TTS-GGUF/confucius4-tts-orig.gguf"),
}
# name, model key, extra generator options
VARIANTS = [
    ("voxcpm2_noref", "voxcpm2", ["--no-reference-text"]),
    ("qwen3_noref", "qwen3", ["--no-reference-text", "--extra", "--request-option", "x_vector_only_mode=true"]),
    ("higgs_noref", "higgs", ["--no-reference-text"]),
    ("cosyvoice3_cross", "cosyvoice3", ["--no-reference-text", "--language", "", "--extra", "--request-option", "template_name=cross_lingual"]),
    ("confucius4_noref", "confucius4", ["--no-reference-text"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--models-root", required=True)
    ap.add_argument("--only", nargs="+", help="variant names to run")
    ap.add_argument("--limit", type=int, help="first N lines only (quick check)")
    args = ap.parse_args()
    generator = Path(__file__).with_name("supravoice_tts_generate_audiocpp.py")
    for name, key, extra in VARIANTS:
        if args.only and name not in args.only:
            continue
        family, rel = MODELS[key]
        model = Path(args.models_root) / rel
        if not model.exists():
            print(f"{name}: model file not found, skipped: {model}")
            continue
        print(f"\n=== {name}")
        cmd = [sys.executable, str(generator), "--cli", args.cli, "--family", family, "--model", str(model), "--name", name]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        subprocess.run(cmd + extra)


if __name__ == "__main__":
    main()
