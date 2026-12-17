#!/usr/bin/env python3
"""Translate a dub script (English) to Russian with a local LLM, line by line, with context and a length budget.

Talks to any OpenAI-compatible server (llama.cpp `llama-server`, LM Studio, Ollama, ...). Uses only the
Python standard library.

    python scripts/supravoice_translate_lines.py --input results\\dub\\scene3_dub_script.csv ^
        --glossary results\\translation\\glossary_scene3.json --speakers results\\translation\\speakers_scene3.json ^
        --notes results\\translation\\scene3_notes.txt --base-url http://127.0.0.1:8080 --model qwen --output out.csv

Each line gets a character budget (original seconds x chars per second x allowed speed-up). Lines over the
budget are sent back for shortening. Default 19.5 chars per second of speech was measured on one Piper voice; recalibrate for your own Russian voice.
"""
import argparse, csv, json, re, urllib.request
from pathlib import Path

SYSTEM = """You are a professional dubbing translator for video games, translating English dialogue into Russian.
Rules:
- Natural spoken Russian that an actor can say, not literary text. Keep each character's register.
- Keep the intensity of profanity and slang. Do not soften, do not add anything, do not explain.
- A line may be a fragment of one sentence. Translate it so that the fragments read as one sentence in order.
- Use the glossary spelling for names and terms exactly.
- Never exceed max_chars for a line. If the meaning does not fit, compress the wording, never drop key content.
- Address people with ты or вы according to the relationship in the scene and keep it consistent.
Reply with JSON only: a list of objects {"id": "...", "ru": "..."} for every id you were given."""


def call(base, model, messages, temperature, timeout=600):
    body = json.dumps({"model": model, "messages": messages, "temperature": temperature}).encode("utf-8")
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"]


def parse_list(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"\[.*\]", text, flags=re.S)
    if not m:
        raise ValueError("no JSON list in reply")
    return {str(x["id"]): str(x["ru"]).strip() for x in json.loads(m.group(0))}


def fix_asr_names(text, glossary):
    for term in glossary.get("terms", []):
        for wrong in term.get("asr_variants", []):
            text = re.sub(rf"\b{re.escape(wrong)}\b", term["en"], text)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="dub script csv: line_id,start,end,character,text")
    ap.add_argument("--output", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="local")
    ap.add_argument("--glossary")
    ap.add_argument("--speakers")
    ap.add_argument("--notes")
    ap.add_argument("--window", type=int, default=10, help="lines translated per request")
    ap.add_argument("--context", type=int, default=4, help="previous translated lines shown as context")
    ap.add_argument("--chars-per-second", type=float, default=19.5)
    ap.add_argument("--max-speedup", type=float, default=1.15)
    ap.add_argument("--shorten-tries", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.3)
    args = ap.parse_args()

    glossary = json.loads(Path(args.glossary).read_text(encoding="utf-8")) if args.glossary else {}
    speakers = json.loads(Path(args.speakers).read_text(encoding="utf-8")) if args.speakers else {}
    notes = Path(args.notes).read_text(encoding="utf-8").strip() if args.notes else ""
    with open(args.input, encoding="utf-8-sig", newline="") as f:
        lines = list(csv.DictReader(f))
    for ln in lines:
        ln["en"] = fix_asr_names(ln.get("en") or ln["text"], glossary)
        ln["seconds"] = float(ln["end"]) - float(ln["start"])
        ln["budget"] = max(6, int(ln["seconds"] * args.chars_per_second * args.max_speedup))
        ln["character"] = ln.get("character") or "unknown"
    head = ["Scene: " + notes] if notes else []
    if glossary.get("terms"):
        head.append("Glossary: " + "; ".join(f"{t['en']} = {t['ru']}" for t in glossary["terms"]))
    if speakers:
        head.append("Characters: " + "; ".join(f"{k} ({v.get('gender', '?')}, {v.get('note', '')})" for k, v in speakers.items()))
    context_header = "\n".join(head)

    def ask(batch, done, extra=""):
        payload = [{"id": b["line_id"], "speaker": b["character"], "en": b["en"], "max_chars": b["budget"]} for b in batch]
        recent = [{"speaker": d["character"], "en": d["en"], "ru": d["ru"]} for d in done[-args.context:]]
        user = (context_header + "\n\n" + (f"Already translated (context only): {json.dumps(recent, ensure_ascii=False)}\n\n" if recent else "")
                + extra + "Translate these lines:\n" + json.dumps(payload, ensure_ascii=False))
        return parse_list(call(args.base_url, args.model, [{"role": "system", "content": SYSTEM},
                                                           {"role": "user", "content": user}], args.temperature))

    done = []
    for i in range(0, len(lines), args.window):
        batch = lines[i:i + args.window]
        try:
            got = ask(batch, done)
        except Exception as e:          # one retry for a malformed reply
            print("retry:", e)
            got = ask(batch, done)
        for b in batch:
            b["ru"], b["attempts"] = got.get(b["line_id"], ""), 1
        for b in batch:                 # shorten lines that do not fit the time
            tries = 0
            while b["ru"] and len(b["ru"]) > b["budget"] and tries < args.shorten_tries:
                tries += 1
                note = (f"The translation of {b['line_id']} was too long ({len(b['ru'])} chars, limit {b['budget']}): "
                        f"{b['ru']!r}. Rewrite it shorter, same meaning and tone.\n\n")
                try:
                    shorter = ask([b], done, note).get(b["line_id"], "")
                except Exception:
                    break
                b["attempts"] += 1
                if shorter and len(shorter) < len(b["ru"]):
                    b["ru"] = shorter
        done.extend(batch)
        print(f"{min(i + args.window, len(lines))}/{len(lines)}", flush=True)

    with open(args.output, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["line_id", "start", "end", "character", "en", "ru", "budget_chars", "ru_chars", "over_budget", "attempts", "model"])
        for d in done:
            w.writerow([d["line_id"], d["start"], d["end"], d["character"], d["en"], d["ru"], d["budget"], len(d["ru"]),
                        int(len(d["ru"]) > d["budget"]), d["attempts"], args.model])
    over = sum(len(d["ru"]) > d["budget"] for d in done)
    missing = sum(not d["ru"] for d in done)
    print(f"done: {len(done)} lines, {over} over budget, {missing} missing -> {args.output}")


if __name__ == "__main__":
    main()
