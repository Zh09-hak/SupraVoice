#!/usr/bin/env python3
"""Check a translation CSV against the project rules and write a side-by-side file for review.

Automatic checks only catch mechanical problems (missing lines, wrong names, Latin leftovers, lines that
are too long). Judging whether the Russian is good still needs a human or a stronger reviewer.

    python scripts/supravoice_score_translation.py --candidate out.csv ^
        --gold results\\translation\\scene3_gold_ru.csv --glossary results\\translation\\glossary_scene3.json
"""
import argparse, csv, json, re
from pathlib import Path

import numpy as np


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["line_id"]: r for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--glossary")
    ap.add_argument("--chars-per-second", type=float, default=19.5)
    ap.add_argument("--max-speedup", type=float, default=1.15)
    ap.add_argument("--out", help="side-by-side markdown (default: next to the candidate)")
    args = ap.parse_args()

    cand, gold = read(args.candidate), read(args.gold)
    terms = json.loads(Path(args.glossary).read_text(encoding="utf-8"))["terms"] if args.glossary else []
    problems = {k: [] for k in gold}
    missing = [k for k in gold if not (cand.get(k, {}).get("ru") or "").strip()]
    for k in missing:
        problems[k].append("missing")
    ratios, over = [], 0
    for k, g in gold.items():
        c = (cand.get(k, {}).get("ru") or "").strip()
        if not c:
            continue
        ratios.append(len(c) / max(len(g["ru_gold"]), 1))
        seconds = float(g["end"]) - float(g["start"])
        if len(c) > seconds * args.chars_per_second * args.max_speedup:
            over += 1
            problems[k].append("too long for the time")
        if re.search(r"[A-Za-z]{2,}", c):
            problems[k].append("Latin letters left")
        for t in terms:
            if t["en"].lower() in g["en"].lower() and t["ru"][:4].lower() not in c.lower():
                problems[k].append(f"term {t['en']} -> {t['ru']} not used")
    n = len(gold)
    print(f"lines: {n - len(missing)}/{n} translated")
    print(f"length vs gold (chars): median {np.median(ratios):.2f}, over 1.3x on {sum(r > 1.3 for r in ratios)} lines")
    print(f"too long for the original time: {over} lines")
    print(f"glossary misses: {sum(any(p.startswith('term') for p in v) for v in problems.values())} lines")
    print(f"Latin letters left: {sum('Latin letters left' in v for v in problems.values())} lines")
    out = Path(args.out) if args.out else Path(args.candidate).with_suffix(".compare.md")
    with out.open("w", encoding="utf-8") as f:
        f.write("| id | who | EN | gold | candidate | flags |\n|---|---|---|---|---|---|\n")
        for k, g in gold.items():
            c = (cand.get(k, {}).get("ru") or "").replace("|", "/")
            f.write(f"| {k[-3:]} | {g['character'][:8]} | {g['en'].replace('|', '/')} | {g['ru_gold']} | {c} | {'; '.join(problems[k])} |\n")
    print("side by side:", out)


if __name__ == "__main__":
    main()
