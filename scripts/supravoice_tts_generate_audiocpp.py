#!/usr/bin/env python3
"""Generate Russian dubbed lines with a local audio.cpp CLI (Vulkan on AMD, no CUDA).

Reads results/tts_eval/lines.csv and refs.csv (built by supravoice_tts_eval_set.py), calls the audio.cpp
executable once per line in clone mode with the character's English reference clip, and writes 24 kHz mono WAVs
to results/tts_eval/<name>/. Existing files are skipped, so an interrupted run can be repeated. The audio.cpp
executable and GGUF models are installed separately; see docs/TTS_SETUP_AUDIOCPP.md. This script never downloads
models and never uploads anything.

Example (Higgs Audio v3, after installing audio.cpp):
    python scripts/supravoice_tts_generate_audiocpp.py --cli C:\\audiocpp\\audiocpp_cli.exe \\
        --family higgs_audio_tts --model C:\\audiocpp\\models\\higgs-audio-v3-tts-4b-q8_0.gguf --name higgs_v3

Other families: qwen3_tts, voxcpm2, cosyvoice3, confucius4_tts (check exact names with `audiocpp_cli --list-families`).
Unknown per-family options can be passed through with --extra, e.g. --extra --request-option seed=1.
The command line follows the audio.cpp documentation example for Higgs; it has not been verified against a real
executable yet. If a family needs different flags, adjust build_command() and record the change in the report.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_refs(path: Path) -> dict[str, dict]:
    refs = {}
    for row in csv.DictReader(path.open(encoding="utf-8-sig", newline="")):
        refs.setdefault(row["speaker"], row)  # first clip per character
    return refs


def build_command(args, line: dict, ref: dict, out_path: Path) -> list[str]:
    cmd = [args.cli, "--task", args.task, "--family", args.family, "--model", str(args.model),
           "--text", line["ru_text"], "--reference-audio", str(ROOT / ref["clip"]), "--output", str(out_path)]
    if args.language:
        cmd += ["--language", args.language]
    if not args.no_reference_text:
        cmd += ["--reference-text", ref["ref_text"]]
    if args.extra:
        cmd += args.extra
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cli", required=True, help="path to audiocpp_cli executable")
    ap.add_argument("--family", required=True, help="audio.cpp family, e.g. higgs_audio_tts, qwen3_tts, voxcpm2")
    ap.add_argument("--model", required=True, type=Path, help="path to the GGUF model file")
    ap.add_argument("--name", required=True, help="variant name; output goes to results/tts_eval/<name>/")
    ap.add_argument("--task", default="clon", help="audio.cpp task name for cloning (default: clon; check --list-tasks)")
    ap.add_argument("--language", default="ru", help="target language code passed to the CLI; empty string omits the flag")
    ap.add_argument("--no-reference-text", action="store_true",
                    help="send only the reference audio, without its English transcript (cross-lingual cloning)")
    ap.add_argument("--lines", type=Path, default=ROOT / "results/tts_eval/lines.csv")
    ap.add_argument("--refs", type=Path, default=ROOT / "results/tts_eval/refs.csv")
    ap.add_argument("--limit", type=int, help="generate only the first N lines (quick check)")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, help="extra arguments passed to the CLI verbatim")
    args = ap.parse_args()

    if not Path(args.cli).exists():
        print(f"audio.cpp executable not found: {args.cli}", file=sys.stderr)
        return 2
    if not args.model.exists():
        print(f"model file not found: {args.model}", file=sys.stderr)
        return 2
    refs = load_refs(args.refs)
    lines = list(csv.DictReader(args.lines.open(encoding="utf-8-sig", newline="")))
    if args.limit:
        lines = lines[: args.limit]
    out_dir = ROOT / "results/tts_eval" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "_errors.log"

    made = skipped = failed = 0
    for line in lines:
        ref = refs.get(line["speaker"])
        if ref is None:
            print(f"{line['line_id']}: no reference for {line['speaker']}", file=sys.stderr)
            failed += 1
            continue
        out_path = out_dir / f"{line['line_id']}.wav"
        if out_path.exists() and out_path.stat().st_size > 1000:
            skipped += 1
            continue
        cmd = build_command(args, line, ref, out_path)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        if proc.returncode != 0 or not out_path.exists():
            failed += 1
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"--- {line['line_id']}\n{' '.join(cmd)}\nstdout: {proc.stdout[-2000:]}\nstderr: {proc.stderr[-2000:]}\n")
            print(f"{line['line_id']}: FAILED (see {log_path})")
        else:
            made += 1
            print(f"{line['line_id']}: ok")
    print(f"done: {made} generated, {skipped} skipped, {failed} failed -> {out_dir}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
