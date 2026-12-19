#!/usr/bin/env python3
"""Build a small, fair test set for comparing voice-cloning TTS models.

From scene 3: one reference clip per character (the character's own English voice, 6-10 s) and up to 4 test
lines per character with their Russian text (the hand-checked gold translation, so translation quality is not a
variable). Reference lines are excluded from the test lines.

    python scripts/supravoice_make_tts_eval_set.py            (run from the repository root)
Output: results/tts_eval/refs/<Character>.wav, refs.csv, lines.csv
"""
import csv, re
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

SCENE = Path("results/scene3")
OUT = Path("results/tts_eval")
CANON = {"Senator Blade": "Senator Blake"}
REF_MAX, REF_MIN, LINES_PER_CHARACTER = 10.0, 6.0, 4


def main():
    gold = {r["line_id"][-3:]: r for r in csv.DictReader(
        open("results/translation/scene3_gold_ru.csv", encoding="utf-8-sig"))}
    turns = []
    for line in (SCENE / "scene3_labels.txt").read_text(encoding="utf-8-sig").splitlines():
        m = re.match(r'^T(\d+)\s*\[([\d.]+)-([\d.]+)\]\s*"(.*)"\s*=>\s*(.*)$', line)
        if m:
            turns.append(dict(n=m[1], start=float(m[2]), end=float(m[3]), en=gold[m[1]]["en"],
                              who=CANON.get(m[5].strip(), m[5].strip())))
    by = defaultdict(list)
    for t in turns:
        by[t["who"]].append(t)

    (OUT / "refs").mkdir(parents=True, exist_ok=True)
    refs, lines, used = [], [], set()
    for who, ts in sorted(by.items()):
        chosen, total = [], 0.0
        for t in sorted(ts, key=lambda t: -(t["end"] - t["start"])):      # longest clean turns first
            d = t["end"] - t["start"]
            if total + d <= REF_MAX and (d >= 1.5 or total < REF_MIN):
                chosen.append(t)
                total += d
            if total >= REF_MIN:
                break
        chosen.sort(key=lambda t: t["start"])
        pieces = []
        for t in chosen:
            x, sr = sf.read(SCENE / "clips" / f"T{t['n']}.wav", dtype="float32")
            offset = int(min(0.15, t["start"]) * sr)
            pieces += [x[offset:offset + int((t["end"] - t["start"]) * sr)], np.zeros(int(0.25 * sr), dtype="float32")]
        name = who.replace(" ", "_")
        sf.write(OUT / "refs" / f"{name}.wav", np.concatenate(pieces[:-1]), sr)
        used.update(t["n"] for t in chosen)
        refs.append([who, f"refs/{name}.wav", " ".join(t["en"] for t in chosen), f"{total:.1f}",
                     " ".join("T" + t["n"] for t in chosen)])
    for who, ts in sorted(by.items()):
        free = sorted((t for t in ts if t["n"] not in used), key=lambda t: t["end"] - t["start"])
        if not free:
            continue
        pick = {free[0]["n"], free[-1]["n"], free[len(free) // 2]["n"]}        # a short, a medium, a long line
        swear = [t for t in free if re.search(r"fuck|shit|bastard|ass", t["en"], re.I)]
        if swear:
            pick.add(swear[0]["n"])
        for t in free:
            if t["n"] in pick and len(lines) < 100 and sum(l[1] == who for l in lines) < LINES_PER_CHARACTER:
                g = gold[t["n"]]
                lines.append([g["line_id"], who, g["ru_gold"], g["en"], f"{t['end'] - t['start']:.2f}", f"refs/{who.replace(' ', '_')}.wav"])
    with open(OUT / "refs.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["character", "ref_wav", "ref_text_en", "seconds", "source_lines"])
        w.writerows(refs)
    with open(OUT / "lines.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["line_id", "character", "text_ru", "text_en", "orig_seconds", "ref_wav"])
        w.writerows(sorted(lines))
    print(f"{len(refs)} reference voices, {len(lines)} test lines")
    for r in refs:
        print(f"  {r[0]:14} reference {r[3]} s from {r[4]}; test lines: {sum(l[1] == r[0] for l in lines)}")


if __name__ == "__main__":
    main()
