#!/usr/bin/env python3
"""Mark word stress in the Russian test lines, for TTS models whose Russian text frontend does not place it.

Confucius4-TTS reads Russian well but puts the stress in the wrong place almost everywhere (audio.cpp documents Russian
as an experimental path with incomplete text normalization). This writes two copies of lines.csv:
  lines_stress_acute.csv  stress as a combining acute accent after the vowel:  дела́
  lines_stress_plus.csv   stress as a plus before the vowel:                   д+ела (a convention some TTS models use)
Then generate with --lines, for example:
    python scripts\\supravoice_tts_generate_audiocpp.py ... --name confucius4_stress_acute --lines results\\tts_eval\\lines_stress_acute.csv
Needs:  pip install stressonnx razdel   (the stress model is downloaded on first use)
Whether a model understands either mark is not known in advance, so both versions are written and compared by ear.
"""
import argparse, csv
from pathlib import Path

ACUTE = "\u0301"


def to_plus(text):
    out, i = [], 0
    while i < len(text):
        if i + 1 < len(text) and text[i + 1] == ACUTE:
            out.append("+" + text[i])
            i += 2
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default="results/tts_eval")
    args = ap.parse_args()
    try:
        from stressonnx import stress
    except ImportError:
        raise SystemExit("pip install stressonnx razdel")
    base = Path(args.eval_dir)
    with open(base / "lines.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["text_ru"] = stress(r["text_ru"], "ru")
    for name, convert in (("acute", lambda t: t), ("plus", to_plus)):
        with open(base / f"lines_stress_{name}.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows({**r, "text_ru": convert(r["text_ru"])} for r in rows)
    print(f"wrote {len(rows)} lines, example: {rows[0]['text_ru']}  ->  {to_plus(rows[0]['text_ru'])}")


if __name__ == "__main__":
    main()
