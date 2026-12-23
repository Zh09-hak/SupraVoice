#!/usr/bin/env python3
"""Generate the TTS test lines with audio.cpp (audiocpp_cli), one model at a time.

For every line in results/tts_eval/lines.csv it clones the voice from the character's reference clip and writes
results/tts_eval/<name>/<line_id>.wav, ready for supravoice_tts_benchmark.py. Lines that already exist are skipped.

    python scripts/supravoice_tts_generate_audiocpp.py --cli C:\\audiocpp\\audiocpp_cli.exe ^
        --family higgs_audio_tts --model C:\\audiocpp\\models\\Higgs-Audio-v3-TTS-4B-GGUF\\higgs-audio-v3-tts-4b-q8_0.gguf ^
        --name higgs_v3_q8

The language is passed as --language ru by default (without it several models read Russian text with English
pronunciation). Use --language "" to leave it out. --no-reference-text sends only the reference audio, without its
transcript, which can reduce the foreign accent carried over from an English reference (not every model supports it).
Use --extra for options that only some models take; everything after --extra goes to audiocpp_cli unchanged.
Full error text of failed lines is written to <model folder>/_errors.log.
The command line follows the example in audio.cpp's docs/models/higgs_audio_tts.md.
"""
import argparse, csv, subprocess, sys, time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True, help="path to audiocpp_cli(.exe)")
    ap.add_argument("--family", required=True, help="audio.cpp family, e.g. higgs_audio_tts, qwen3_tts, voxcpm2")
    ap.add_argument("--model", required=True, help="path to the model .gguf")
    ap.add_argument("--name", required=True, help="folder name for this model under results/tts_eval")
    ap.add_argument("--backend", default="vulkan")
    ap.add_argument("--eval-dir", default="results/tts_eval")
    ap.add_argument("--limit", type=int, help="only the first N lines (quick check)")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--task", default="clon", help='audiocpp_cli task: clon (default) or tts (some models, e.g. Qwen3, use only the voice here)')
    ap.add_argument("--refs-dir", default="refs", help="reference clips folder under the eval dir (refs or refs_clean)")
    ap.add_argument("--lines", help="lines csv to use instead of <eval-dir>/lines.csv (same columns)")
    ap.add_argument("--no-language", action="store_true", help="do not pass --language (CosyVoice3 does not accept it)")
    ap.add_argument("--language", default="ru", help='language code for audiocpp_cli (default ru, "" = do not pass)')
    ap.add_argument("--no-reference-text", action="store_true", help="send the reference audio without its transcript")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="extra options for audiocpp_cli")
    args = ap.parse_args()

    base = Path(args.eval_dir)
    lines = list(csv.DictReader(open(args.lines or base / "lines.csv", encoding="utf-8-sig")))[: args.limit]
    refs = {r["character"]: r for r in csv.DictReader(open(base / "refs.csv", encoding="utf-8-sig"))}
    out_dir = base / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    times, failed = [], []
    for i, ln in enumerate(lines, 1):
        out = out_dir / f"{ln['line_id']}.wav"
        if out.exists():
            continue
        ref = refs[ln["character"]]
        cmd = [args.cli, "--task", args.task, "--family", args.family, "--model", args.model, "--backend", args.backend,
               "--text", ln["text_ru"], "--voice-ref", str(base / args.refs_dir / Path(ref["ref_wav"]).name)]
        if not args.no_reference_text:
            cmd += ["--reference-text", ref["ref_text_en"]]
        if args.language and not args.no_language:
            cmd += ["--language", args.language]
        cmd += ["--out", str(out), *args.extra]
        started = time.time()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
        except subprocess.TimeoutExpired:
            failed.append((ln["line_id"], "timeout"))
            continue
        took = time.time() - started
        if p.returncode != 0 or not out.exists():
            with open(out_dir / "_errors.log", "a", encoding="utf-8") as log:
                log.write(f"=== {ln['line_id']} exit {p.returncode}\ncommand: {' '.join(cmd)}\n{p.stdout}\n{p.stderr}\n")
            failed.append((ln["line_id"], (p.stderr or p.stdout).strip()[-300:]))
            print(f"[{i}/{len(lines)}] {ln['line_id']} FAILED")
            continue
        times.append(took)
        print(f"[{i}/{len(lines)}] {ln['line_id']} {ln['character']:14} {took:5.1f} s", flush=True)
    done = len(list(out_dir.glob("*.wav")))
    print(f"\n{args.name}: {done}/{len(lines)} files in {out_dir}" + (f", median {sorted(times)[len(times) // 2]:.1f} s per line" if times else ""))
    for lid, why in failed[:5]:
        print(f"  failed {lid}: {why}")
    sys.exit(1 if failed and not done else 0)


if __name__ == "__main__":
    main()
