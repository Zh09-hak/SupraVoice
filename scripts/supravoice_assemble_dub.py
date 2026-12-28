#!/usr/bin/env python3
"""Assemble a dubbed scene: place generated lines into the original dialogue channel at their original times.

For each line the script: resamples the TTS wav to the original rate, speeds it up with ffmpeg atempo (capped at
--max-speed) if it does not fit before the next line starts, matches its loudness to the original line, mutes the
original speech window and mixes the dub in. Writes the dubbed mono channel, an assembly report, and optionally a
full multichannel file with the dialogue channel replaced (the game source file is only read).

    python scripts\\supravoice_assemble_dub.py --dub-dir results\\scene3_dub --wav-dir results\\scene3_dub\\scene3_f5 ^
        --original samples\\fmv_0391_channel03.wav ^
        --multichannel "C:\\Users\\Zhores\\Desktop\\Mafia3VO\\wav_all\\fmv_0391_a2_spoke_sitdown_0.wav" --channel 3
"""
import argparse
import csv
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def rms(x):
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dub-dir", required=True, help="folder with lines.csv (line_id,start,end,character)")
    ap.add_argument("--lines", default="lines.csv")
    ap.add_argument("--wav-dir", required=True, help="folder with <line_id>.wav from the TTS")
    ap.add_argument("--original", required=True, help="original mono dialogue channel wav")
    ap.add_argument("--multichannel", help="original game wav with all channels; only read")
    ap.add_argument("--channel", type=int, default=3, help="1-based dialogue channel in the multichannel file")
    ap.add_argument("--max-speed", type=float, default=1.15)
    ap.add_argument("--gap", type=float, default=0.03, help="keep this much silence before the next line starts")
    ap.add_argument("--max-gain-db", type=float, default=12.0)
    ap.add_argument("--out", help="output folder; default <dub-dir>/assembly")
    args = ap.parse_args()

    base = Path(args.dub_dir)
    out = Path(args.out) if args.out else base / "assembly"
    out.mkdir(parents=True, exist_ok=True)
    lines = list(csv.DictReader(open(base / args.lines, encoding="utf-8-sig")))
    orig, sr = sf.read(args.original, dtype="float32")
    if orig.ndim > 1:
        orig = orig.mean(axis=1)
    mixed = orig.copy()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg not found in PATH")

    report, missing, sped, overflow = [], [], 0, []
    for i, ln in enumerate(lines):
        wav = Path(args.wav_dir) / f"{ln['line_id']}.wav"
        start, end = float(ln["start"]), float(ln["end"])
        if not wav.exists():
            missing.append(ln["line_id"])
            continue
        x, wsr = sf.read(wav, dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        if wsr != sr:
            x = resample_poly(x, sr, wsr).astype("float32")
        next_start = float(lines[i + 1]["start"]) if i + 1 < len(lines) else len(orig) / sr
        window = max(next_start - args.gap - start, 0.2)
        speed = 1.0
        if len(x) / sr > window:
            speed = min(len(x) / sr / window, args.max_speed)
            with tempfile.TemporaryDirectory() as td:
                src, dst = Path(td) / "in.wav", Path(td) / "out.wav"
                sf.write(src, x, sr)
                subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(src),
                                "-filter:a", f"atempo={speed:.4f}", str(dst)], check=True)
                x, _ = sf.read(dst, dtype="float32")
            sped += 1
        dur = len(x) / sr
        if dur > window + 0.01:
            overflow.append((ln["line_id"], dur - window))
        a, b = int(start * sr), min(int(end * sr), len(orig))
        target = rms(orig[a:b])
        gain_db = 0.0
        if target > 1e-4 and rms(x) > 1e-4:
            gain = target / rms(x)
            gain_db = 20 * np.log10(gain)
            gain_db = float(np.clip(gain_db, -args.max_gain_db, args.max_gain_db))
            x = x * (10 ** (gain_db / 20))
        peak = float(np.max(np.abs(x))) if len(x) else 0.0
        if peak > 0.95:
            x = x * (0.95 / peak)
        mixed[a:b] = 0.0
        e = min(a + len(x), len(mixed))
        mixed[a:e] += x[: e - a]
        report.append([ln["line_id"], ln["character"], f"{start:.2f}", f"{end:.2f}", f"{dur:.2f}",
                       f"{speed:.3f}", f"{gain_db:+.1f}", "yes" if dur <= window + 0.01 else "no",
                       f"{max(dur - window, 0):.2f}"])

    mono_out = out / (Path(args.original).stem + "_ru.wav")
    sf.write(mono_out, mixed, sr, subtype="PCM_16")
    with open(out / "assembly_report.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["line_id", "character", "start", "end", "dub_seconds", "speed", "gain_db", "fits_window", "overflow_seconds"])
        w.writerows(report)
    print(f"{len(report)} lines placed, {len(missing)} missing, {sped} sped up (cap {args.max_speed}), "
          f"{len(overflow)} overflow their window")
    for lid, ov in overflow:
        print(f"  overflow: {lid} +{ov:.2f}s into the next line")
    if missing:
        print("  missing:", ", ".join(missing))
    print("mono:", mono_out)

    if args.multichannel:
        mc, mcsr = sf.read(args.multichannel, dtype="float32", always_2d=True)
        ch = args.channel - 1
        if mcsr != sr or mc.shape[1] <= ch:
            raise SystemExit(f"multichannel file: {mcsr} Hz, {mc.shape[1]} channels; expected {sr} Hz and channel {args.channel}")
        n = min(len(mc), len(orig))
        diff = float(np.max(np.abs(mc[:n, ch] - orig[:n])))
        if diff > 0.01:
            raise SystemExit(f"channel {args.channel} of the game file differs from --original (max diff {diff:.3f}); not replacing")
        if len(mc) != len(mixed):
            print(f"  warning: game file {len(mc)/mcsr:.2f}s vs mono {len(mixed)/sr:.2f}s; padding with zeros")
            mixed = np.pad(mixed, (0, max(len(mc) - len(mixed), 0)))[: len(mc)]
        mc[:, ch] = mixed
        mc_out = out / (Path(args.multichannel).stem + "_ru_8ch.wav")
        sf.write(mc_out, mc, mcsr, subtype="PCM_16")
        print("multichannel:", mc_out)


if __name__ == "__main__":
    main()
