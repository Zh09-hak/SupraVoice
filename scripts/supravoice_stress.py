#!/usr/bin/env python3
"""Put Russian word stress on lines.csv as well as possible, combining several engines.

For every word with two or more vowels: the project dictionary wins (names); otherwise, when the engines disagree and
--llm-url is given, a local LLM picks the reading that fits the sentence; without it the majority (or the first engine)
wins. With --gold (your hand-checked file) the accuracy of each engine and of the result is printed.

    pip install "stressonnx==0.0.3a32" silero-stress torch        (plain `pip install stressonnx` gives an old version)
    python scripts\\supravoice_stress.py --gold results\\tts_eval\\lines_stress_acute.csv ^
        --llm-url http://127.0.0.1:1234 --llm-model gemma-4-26b-a4b-it
Writes results\\tts_eval\\lines_stress_best.csv.  Engines: ruaccent-silero, ruaccent, silero-onnx (stressonnx), silero
(silero_stress package). Names go to results\\tts_eval\\stress_dictionary.json; a trailing * matches word endings.
"""
import argparse, csv, json, re, urllib.request
from collections import Counter
from pathlib import Path

ACUTE, VOWELS = "\u0301", "аеёиоуыэюя"
WORD = re.compile(f"[А-Яа-яЁё{ACUTE}+]+")
DEFAULT_DICTIONARY = ["Марка́но", "Ли́нкольн*", "Донова́н*", "Касса́ндр*", "Ви́то", "Барбье́ри", "Гре́ко", "Дусе́"]


def plus_to_acute(text):
    out = re.sub(r"\+([аеиоуыэюяАЕИОУЫЭЮЯ])", "\\1" + ACUTE, text)
    return out.replace("+", "")


def plain(word):
    return word.replace(ACUTE, "").lower().replace("ё", "е")


def stressed(word):
    """(index of the stressed vowel, True if written with ё) or None."""
    n, found = -1, None
    for ch in word.lower():
        if ch in VOWELS:
            n += 1
            if ch == "ё":
                found = (n, True)
        elif ch == ACUTE and n >= 0:
            return (n, False) if found is None else found
    return found


def put(word, mark):
    """Write the chosen stress onto the original word."""
    index, yo = mark
    out, n = [], -1
    for ch in word.replace(ACUTE, ""):
        if ch.lower() in VOWELS:
            n += 1
            if n == index:
                if yo and ch.lower() == "е":
                    ch = "Ё" if ch.isupper() else "ё"
                out.append(ch if ch.lower() == "ё" else ch + ACUTE)
                continue
        out.append(ch)
    return "".join(out)


def load_engine(name):
    if name == "silero":
        from silero_stress import load_accentor
        accentor = load_accentor()
        return lambda t: plus_to_acute(accentor(t))
    from stressonnx import stress
    model = {"silero-onnx": "silero"}.get(name, name)
    return lambda t: stress(t, "ru", model=model)


def from_dictionary(word, entries):
    for entry in entries:
        stem, prefix = entry.rstrip("*"), entry.endswith("*")
        if plain(word) == plain(stem) or (prefix and plain(word).startswith(plain(stem))):
            return stressed(stem)
    return None


def ask_llm(url, model, sentence, word, options):
    listing = "\n".join(f"{i}) {o}" for i, o in enumerate(options, 1))
    prompt = (f"Предложение: {sentence}\nКакое ударение в слове «{word}» правильно по смыслу этого предложения? "
              f"Знак ́ стоит после ударной гласной.\n{listing}\nОтветь только номером варианта.")
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "seed": 1}).encode("utf-8")
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        reply = json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"]
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.S)
    m = re.search(r"\d+", reply)
    return int(m.group(0)) - 1 if m and 0 < int(m.group(0)) <= len(options) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default="results/tts_eval")
    ap.add_argument("--engines", nargs="+", default=["ruaccent-silero", "silero", "silero-onnx"])
    ap.add_argument("--gold", help="hand-checked csv with stress marks, to measure accuracy")
    ap.add_argument("--llm-url")
    ap.add_argument("--llm-model", default="local")
    args = ap.parse_args()
    base = Path(args.eval_dir)
    read = lambda p: list(csv.DictReader(open(p, encoding="utf-8-sig", newline="")))
    lines = read(base / "lines.csv")
    dict_path = base / "stress_dictionary.json"
    if not dict_path.exists():
        dict_path.write_text(json.dumps(DEFAULT_DICTIONARY, ensure_ascii=False, indent=1), encoding="utf-8")
    dictionary = json.loads(dict_path.read_text(encoding="utf-8"))

    outputs = {}                                    # engine -> line_id -> list of words
    for name in args.engines:
        try:
            engine = load_engine(name)
            outputs[name] = {r["line_id"]: WORD.findall(engine(r["text_ru"])) for r in lines}
            print("engine ready:", name)
        except Exception as e:
            print(f"engine {name} not used: {e}")
    if not outputs:
        raise SystemExit('no engine available: pip install "stressonnx==0.0.3a32" silero-stress torch')

    gold = {r["line_id"]: WORD.findall(r["text_ru"]) for r in read(args.gold)} if args.gold else {}
    score, total, disagreements, asked = Counter(), 0, 0, 0
    wrong = []
    for r in lines:
        original = WORD.findall(r["text_ru"])
        chosen = []
        for i, word in enumerate(original):
            if sum(c in VOWELS for c in word.lower()) < 2:
                chosen.append(word)
                continue
            votes = {}
            for name, per_line in outputs.items():
                words = per_line[r["line_id"]]
                if len(words) == len(original) and plain(words[i]) == plain(word) and stressed(words[i]):
                    votes[name] = stressed(words[i])
            mark = from_dictionary(word, dictionary)
            if mark is None and votes:
                count = Counter(v[0] for v in votes.values())
                first = next(iter(votes.values()))
                (top, n), *rest = count.most_common()
                if rest:
                    disagreements += 1
                mark = next(v for v in votes.values() if v[0] == top) if not rest or n > rest[0][1] else first
                if rest:                                    # any disagreement: homographs, let the LLM read the sentence
                    if args.llm_url:
                        options = list(dict.fromkeys(votes.values()))
                        try:
                            pick = ask_llm(args.llm_url, args.llm_model, r["text_ru"], word, [put(word, o) for o in options])
                            asked += 1
                            if pick is not None:
                                mark = options[pick]
                        except Exception as e:
                            print("llm request failed:", e)
            result = put(word, mark) if mark else word
            chosen.append(result)
            # accuracy against the hand-checked words
            truth = next((g for g in gold.get(r["line_id"], []) if plain(g) == plain(word) and stressed(g)), None)
            if truth:
                total += 1
                for name in votes:
                    score[name] += votes[name][0] == stressed(truth)[0]
                ok = mark is not None and mark[0] == stressed(truth)[0]
                score["RESULT"] += ok
                if not ok:
                    wrong.append((r["line_id"][-3:], truth, result))
        it = iter(chosen)
        r["text_ru"] = WORD.sub(lambda m: next(it), r["text_ru"])

    out = base / "lines_stress_best.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=lines[0].keys())
        w.writeheader()
        w.writerows(lines)
    print(f"\nwords where the engines disagreed: {disagreements}, decided by the LLM: {asked}")
    if total:
        for name in list(outputs) + ["RESULT"]:
            print(f"  {name:16} {score[name]}/{total} = {score[name] / total:.0%}")
        for lid, truth, result in wrong:
            print(f"    {lid}: yours {truth}   result {result}")
    print("wrote", out)


if __name__ == "__main__":
    main()
