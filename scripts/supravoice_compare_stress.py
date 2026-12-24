#!/usr/bin/env python3
"""Stress the test lines with silero-stress and compare with a hand-checked file, word by word.

The hand-checked file (stress as a combining acute after the vowel) is the reference. Words with one vowel and words
with ё need no mark and are not counted.

    pip install torch silero-stress          (in the stress environment; CPU is enough)
    python scripts\\supravoice_compare_stress.py --gold results\\tts_eval\\lines_stress_acute.csv
Writes results\\tts_eval\\lines_stress_silero.csv (use it with --lines when generating) and prints the accuracy.
"""
import argparse, csv, difflib, re
from pathlib import Path

ACUTE = "\u0301"
VOWELS = "аеёиоуыэюя"


def plus_to_acute(text):
    out = re.sub(r"\+([аеиоуыэюяАЕИОУЫЭЮЯ])", "\\1" + ACUTE, text)
    return out.replace("+", "")                       # ё is always stressed: drop the plus before it


def words(text):
    return re.findall(f"[А-Яа-яЁё{ACUTE}]+", text)


def stress_position(word):
    """Index (among vowels) of the marked vowel, or None."""
    n = -1
    for ch in word.lower():
        if ch in VOWELS:
            n += 1
        elif ch == ACUTE:
            return n
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--eval-dir", default="results/tts_eval")
    args = ap.parse_args()
    try:
        from silero_stress import load_accentor
    except ImportError:
        raise SystemExit("pip install torch silero-stress")
    accentor = load_accentor()
    base = Path(args.eval_dir)
    read = lambda p: list(csv.DictReader(open(p, encoding="utf-8-sig", newline="")))
    lines, gold = read(base / "lines.csv"), {r["line_id"]: r["text_ru"] for r in read(args.gold)}

    total = right = 0
    wrong = []
    for r in lines:
        r["text_ru"] = plus_to_acute(accentor(r["text_ru"]))
        gw, pw = words(gold.get(r["line_id"], "")), words(r["text_ru"])
        key = lambda w: w.lower().replace(ACUTE, "").replace("ё", "е")
        match = difflib.SequenceMatcher(None, [key(w) for w in gw], [key(w) for w in pw], autojunk=False)
        for i, j, n in match.get_matching_blocks():          # align words: the hand-checked text may differ a little
            for g, p in zip(gw[i:i + n], pw[j:j + n]):
                vowels = sum(c in VOWELS for c in g.lower())
                if vowels < 2 or "ё" in g.lower() or stress_position(g) is None:
                    continue
                total += 1
                if stress_position(g) == stress_position(p):
                    right += 1
                else:
                    wrong.append((r["line_id"][-3:], g, p))
    out = base / "lines_stress_silero.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=lines[0].keys())
        w.writeheader()
        w.writerows(lines)
    print(f"silero-stress agrees with your marks on {right}/{total} words ({right / max(total, 1):.0%})")
    for lid, g, p in wrong:
        print(f"  {lid}: yours {g}   silero {p}")
    print("wrote", out)


if __name__ == "__main__":
    main()
