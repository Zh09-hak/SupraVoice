#!/usr/bin/env python3
"""Two-stage voice: take Russian speech from one TTS model and convert its timbre to the character's voice.

Why: models that clone a voice from an English recording tend to speak Russian with an English accent. A voice-conversion
step keeps the speech content and pronunciation of the source and replaces only the speaker. The source can be a
model with a clean Russian accent (VoxCPM2). audio.cpp documents Chatterbox voice conversion (--task vc):
    audiocpp_cli --task vc --family chatterbox --model models/chatterbox --backend cuda --audio source.wav --voice-ref ref.wav --out out.wav

    python scripts\\supravoice_tts_vc_audiocpp.py --cli C:\\audiocpp\\audiocpp_cli.exe --model C:\\audiocpp\\models\\chatterbox ^
        --source voxcpm2_noref --name voxcpm2_to_chatterbox_vc

Reads results/tts_eval/<source>/<line_id>.wav and writes results/tts_eval/<name>/<line_id>.wav. Finished lines are skipped.
Errors go to <name>/_errors.log. Anything after --extra is passed to audiocpp_cli unchanged.
"""
import argparse, csv, subprocess, sys, time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--model", required=True, help="model directory or file for --family")
    ap.add_argument("--family", default="chatterbox")
    ap.add_argument("--source", required=True, help="folder name under results/tts_eval with the source speech")
    ap.add_argument("--name", required=True)
    ap.add_argument("--backend", default="vulkan")
    ap.add_argument("--eval-dir", default="results/tts_eval")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    args = ap.parse_args()

    base = Path(args.eval_dir)
    lines = list(csv.DictReader(open(base / "lines.csv", encoding="utf-8-sig")))[: args.limit]
    out_dir = base / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    failed, times = [], []
    for i, ln in enumerate(lines, 1):
        src, out = base / args.source / f"{ln['line_id']}.wav", out_dir / f"{ln['line_id']}.wav"
        if out.exists():
            continue
        if not src.exists():
            failed.append((ln["line_id"], "source file missing"))
            continue
        cmd = [args.cli, "--task", "vc", "--family", args.family, "--model", args.model, "--backend", args.backend,
               "--audio", str(src), "--voice-ref", str(base / ln["ref_wav"]), "--out", str(out), *args.extra]
        started = time.time()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
        except subprocess.TimeoutExpired:
            failed.append((ln["line_id"], "timeout"))
            continue
        if p.returncode != 0 or not out.exists():
            with open(out_dir / "_errors.log", "a", encoding="utf-8") as log:
                log.write(f"=== {ln['line_id']} exit {p.returncode}\ncommand: {' '.join(cmd)}\n{p.stdout}\n{p.stderr}\n")
            failed.append((ln["line_id"], (p.stderr or p.stdout).strip()[-300:]))
            print(f"[{i}/{len(lines)}] {ln['line_id']} FAILED")
            continue
        times.append(time.time() - started)
        print(f"[{i}/{len(lines)}] {ln['line_id']} {ln['character']:14} {times[-1]:5.1f} s", flush=True)
    done = len(list(out_dir.glob("*.wav")))
    print(f"\n{args.name}: {done}/{len(lines)} files in {out_dir}")
    for lid, why in failed[:5]:
        print(f"  failed {lid}: {why}")
    sys.exit(1 if failed and not done else 0)


if __name__ == "__main__":
    main()
