#!/usr/bin/env python3
"""Run all voice-cloning variants through audio.cpp in one go (uses supravoice_tts_generate_audiocpp.py).

    python scripts\\supravoice_tts_matrix.py --cli C:\\audiocpp\\audiocpp_cli.exe --models-root C:\\audiocpp\\models

Fixes after the first rounds: Qwen3-TTS must be called as task tts to use only the voice, CosyVoice3 takes no
--language, and VoxCPM2 gets a few tuning variants (its "ultimate clone" is opt-in, off in earlier runs).
Models that are not listed here (Higgs, Confucius4, Fish) were run in earlier rounds.
Finished lines are skipped, so the command can be repeated after an interruption. Use --only to run some variants.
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
    # Qwen3 only clones from the voice when called as task tts (task clon needs the reference transcript)
    ("qwen3_voiceonly", "qwen3", ["--task", "tts", "--no-reference-text"]),
    # CosyVoice3 does not accept --language; cross_lingual is its template for a reference in another language
    ("cosyvoice3_cross", "cosyvoice3", ["--no-reference-text", "--language", "", "--extra", "--request-option", "template_name=cross_lingual"]),
    # VoxCPM2 tuning: the default run is reference-only cloning; ultimate_clone continues the (English) reference
    ("voxcpm2_guid3", "voxcpm2", ["--no-reference-text", "--extra", "--guidance-scale", "3.0"]),
    ("voxcpm2_steps20", "voxcpm2", ["--no-reference-text", "--extra", "--num-inference-steps", "20"]),
    ("voxcpm2_ultimate", "voxcpm2", ["--extra", "--request-option", "ultimate_clone=true"]),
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
