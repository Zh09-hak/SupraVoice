import csv
from pathlib import Path

import numpy as np
import soundfile as sf

base = Path("results/tts_eval")
lines = list(csv.DictReader(open(base / "lines.csv", encoding="utf-8-sig")))
runs = ["f5_accent", "f5_accent_v2", "f5_winter", "f5_winter_v2", "confucius4_clean", "higgs_clean"]


def edge_silence(x, sr, floor=0.02, min_run=0.05):
    loud = np.abs(x) > floor
    run = int(min_run * sr)
    start = len(x)
    for i in range(len(x) - run):
        if loud[i:i + run].any():
            start = i
            break
    end = 0
    for i in range(len(x) - run, run, -1):
        if loud[i - run:i].any():
            end = i
            break
    return start / sr, (len(x) - end) / sr


print(f"{'run':18}{'n':>3}{'total_s':>9}{'orig_s':>8}{'ratio':>7}{'lead_max':>9}{'lead_avg':>9}{'tail_max':>9}{'tail_avg':>9}")
for run in runs:
    total = orig = 0.0
    leads, tails, rows = [], [], []
    n = 0
    for ln in lines:
        p = base / run / f"{ln['line_id']}.wav"
        if not p.exists():
            continue
        x, sr = sf.read(p, dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        lead, tail = edge_silence(x, sr)
        dur = len(x) / sr
        total += dur
        orig += float(ln["orig_seconds"])
        leads.append(lead)
        tails.append(tail)
        rows.append((ln["line_id"], dur, float(ln["orig_seconds"]), lead, tail))
        n += 1
    if not n:
        continue
    print(f"{run:18}{n:3d}{total:9.1f}{orig:8.1f}{total/orig:7.2f}{max(leads):9.2f}{np.mean(leads):9.2f}{max(tails):9.2f}{np.mean(tails):9.2f}")
    worst = sorted(rows, key=lambda r: -(r[3] + r[4]))[:3]
    for lid, dur, o, lead, tail in worst:
        print(f"    worst edges: {lid} dur={dur:.2f}s orig={o:.2f}s lead={lead:.2f}s tail={tail:.2f}s")
