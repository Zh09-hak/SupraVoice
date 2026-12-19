#!/usr/bin/env python3
"""Translate a dub script (English) to Russian with a local LLM, line by line, with context and a length budget.

Talks to any OpenAI-compatible server (llama.cpp `llama-server`, LM Studio, Ollama, ...). Uses only the
Python standard library.

    python scripts/supravoice_translate_lines.py --input results\\dub\\scene3_dub_script.csv ^
        --glossary results\\translation\\glossary_scene3.json --speakers results\\translation\\speakers_scene3.json ^
        --notes results\\translation\\scene3_notes.txt --base-url http://127.0.0.1:8080 --model qwen --output out.csv

--sentences rules : lines that are pieces of one English sentence (same speaker, no sentence-ending punctuation,
                    short pause) are translated together as one sentence and the Russian is split back into parts.
--sentences llm   : the model first decides which consecutive lines belong to one sentence (speech recognition often
                    puts a full stop in the middle of a sentence), then the same joint translation is used.

Each line gets a character budget (original seconds x chars per second x allowed speed-up). Lines over the
budget are sent back for shortening. Default 19.5 chars per second of speech was measured on one Piper voice; recalibrate for your own Russian voice.
"""
import argparse, csv, json, re, time, urllib.request
from pathlib import Path

SYSTEM = """You are a professional dubbing translator for video games, translating English dialogue into Russian.
Rules:
- Natural spoken Russian that an actor can say, not literary text. Keep each character's register.
- Keep the intensity of profanity and slang. Do not soften, do not add anything, do not explain.
- A line may be a fragment of one sentence. Translate it so that the fragments read as one sentence in order.
- An item with "parts" is ONE sentence spoken in pieces. Translate the whole sentence naturally, then split the
  Russian into exactly as many parts as given, keeping the order and the meaning of each piece close to the
  English piece it belongs to. Answer such an item with {"id": "...", "ru_parts": ["...", "..."]}.
- Use the glossary spelling for names and terms exactly.
- Never exceed max_chars for a line. If the meaning does not fit, compress the wording, never drop key content.
- Address people with ты or вы according to the relationship in the scene and keep it consistent.
Reply with JSON only: a list of objects {"id": "...", "ru": "..."} for every id you were given."""


def call(base, model, messages, temperature, timeout=600, seed=None):
    payload = {"model": model, "messages": messages, "temperature": temperature}
    if seed is not None:
        payload["seed"] = seed
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"]


def parse_list(text):
    """Find the first JSON value in a model reply. Accepts a list, a single object, or an object wrapping a list."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    decoder, value = json.JSONDecoder(), None
    for m in re.finditer(r"[\[{]", text):
        try:
            candidate, _ = decoder.raw_decode(text[m.start():])
        except ValueError:
            continue
        if isinstance(candidate, dict) or (isinstance(candidate, list) and candidate and all(isinstance(c, dict) for c in candidate)):
            value = candidate
            break
    if isinstance(value, dict):
        lists = [v for v in value.values() if isinstance(v, list) and v and isinstance(v[0], dict)]
        value = lists[0] if lists else [value]
    if not isinstance(value, list):
        raise ValueError("no JSON in reply")
    out = {}
    for x in value:
        if "ru_parts" in x:
            out[str(x["id"])] = [str(p).strip() for p in x["ru_parts"]]
        else:
            out[str(x["id"])] = str(x["ru"]).strip()
    return out


SENTENCE_END = re.compile(r"[.?!\u2026][\"'\u201d)]*$")


GROUPING_PROMPT = """You get consecutive spoken lines of a video game dialogue, produced by speech recognition.
Punctuation is unreliable: a full stop may appear in the middle of a sentence. Find the places where several
consecutive lines of the SAME speaker are pieces of ONE sentence spoken in a row (usually a short pause).
Reply with JSON only: {"groups": [["id1", "id2"], ["id5", "id6", "id7"]]}. List only groups of 2 or more lines.
Lines that are complete sentences on their own must not be listed. Use only ids you were given, in order."""


def llm_groups(lines, base_url, model, seed, window=40, step=35):
    """Ask the model which consecutive lines form one sentence. Returns a list of lists of line ids."""
    ids = [ln["line_id"] for ln in lines]
    found, taken = [], set()
    for i in range(0, max(len(lines) - 5, 1), step):
        chunk = lines[i:i + window]
        items = []
        for k, ln in enumerate(chunk):
            before = float(ln["start"]) - float(chunk[k - 1]["end"]) if k else None
            items.append({"id": ln["line_id"], "speaker": ln["character"], "en": ln["en"],
                          "pause_before_s": None if before is None else round(before, 2)})
        try:
            reply = call(base_url, model, [{"role": "system", "content": GROUPING_PROMPT},
                                            {"role": "user", "content": json.dumps(items, ensure_ascii=False)}], 0.0, seed=seed)
            text = re.sub(r"<think>.*?</think>", "", reply, flags=re.S)
            value = None
            for m in re.finditer(r"[\[{]", text):
                try:
                    cand, _ = json.JSONDecoder().raw_decode(text[m.start():])
                except ValueError:
                    continue
                if isinstance(cand, (dict, list)):
                    value = cand
                    break
            groups = value.get("groups", []) if isinstance(value, dict) else value
        except Exception as e:
            print(f"grouping request failed for lines {i}-{i + window}: {e}")
            continue
        by_id = {ln["line_id"]: ln for ln in lines}
        for g in groups or []:
            g = [str(x) for x in g]
            ok = (len(g) >= 2 and all(x in by_id for x in g) and not (set(g) & taken)
                  and [ids.index(x) for x in g] == list(range(ids.index(g[0]), ids.index(g[0]) + len(g)))
                  and len({by_id[x]["character"] for x in g}) == 1)
            if ok:
                found.append(g)
                taken.update(g)
    return found


def units_from_groups(lines, groups):
    start_of = {g[0]: g for g in groups}
    member = {x for g in groups for x in g}
    units, by_id = [], {ln["line_id"]: ln for ln in lines}
    for ln in lines:
        if ln["line_id"] in start_of:
            units.append([by_id[x] for x in start_of[ln["line_id"]]])
        elif ln["line_id"] not in member:
            units.append([ln])
    return units


def make_units(lines, sentences, max_gap):
    """Group lines into translation units. Without --sentences every line is its own unit."""
    units = []
    for ln in lines:
        prev = units[-1][-1] if units else None
        joins = (sentences and prev is not None and prev["character"] == ln["character"]
                 and not SENTENCE_END.search(prev["en"].strip())
                 and float(ln["start"]) - float(prev["end"]) <= max_gap)
        if joins:
            units[-1].append(ln)
        else:
            units.append([ln])
    return units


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
    ap.add_argument("--seed", type=int, help="fixed seed, so two runs can be compared fairly")
    ap.add_argument("--sentences", nargs="?", const="rules", choices=["rules", "llm"],
                    help="translate sentence pieces together (rules: punctuation and pause; llm: the model decides)")
    ap.add_argument("--max-gap", type=float, default=1.5, help="seconds of silence that end a sentence group")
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

    def payload_of(unit, uid):
        if len(unit) == 1:
            b = unit[0]
            return {"id": uid, "speaker": b["character"], "en": b["en"], "max_chars": b["budget"]}
        return {"id": uid, "speaker": unit[0]["character"],
                "parts": [{"en": b["en"], "max_chars": b["budget"]} for b in unit]}

    def ask(units, done, extra=""):
        payload = [payload_of(u, f"U{i}") for i, u in units]
        recent = [{"speaker": d["character"], "en": d["en"], "ru": d["ru"]} for d in done[-args.context:]]
        user = (context_header + "\n\n" + (f"Already translated (context only): {json.dumps(recent, ensure_ascii=False)}\n\n" if recent else "")
                + extra + "Translate these items:\n" + json.dumps(payload, ensure_ascii=False))
        return parse_list(call(args.base_url, args.model, [{"role": "system", "content": SYSTEM},
                                                           {"role": "user", "content": user}], args.temperature, seed=args.seed))

    def apply(unit, value):
        """Put a model answer onto the lines of a unit. Returns False if the shape is wrong."""
        if len(unit) == 1:
            unit[0]["ru"] = value if isinstance(value, str) else ""
            return bool(unit[0]["ru"])
        if isinstance(value, list) and len(value) == len(unit):
            for b, ru in zip(unit, value):
                b["ru"] = ru
            return True
        return False

    def over(unit):
        return [b for b in unit if b["ru"] and len(b["ru"]) > b["budget"]]

    started = time.time()
    if args.sentences == "llm":
        groups = llm_groups(lines, args.base_url, args.model, args.seed)
        print(f"model grouped {len(groups)} multi-line sentences")
        units = units_from_groups(lines, groups)
    else:
        units = make_units(lines, args.sentences == "rules", args.max_gap)
    multi = sum(len(u) > 1 for u in units)
    print(f"{len(lines)} lines -> {len(units)} translation units ({multi} multi-line sentences)")
    done = []
    for i in range(0, len(units), args.window):
        batch = list(enumerate(units[i:i + args.window]))
        try:
            got = ask(batch, done)
        except Exception as e:          # one retry for a malformed reply
            print("retry:", e)
            got = ask(batch, done)
        for k, unit in batch:
            for b in unit:
                b["ru"], b["attempts"] = "", 1
            if not apply(unit, got.get(f"U{k}")) and len(unit) > 1:
                for b in unit:          # wrong number of parts: fall back to one line at a time
                    try:
                        apply([b], ask([(0, [b])], done).get("U0"))
                    except Exception:
                        pass
                    b["attempts"] += 1
        for k, unit in batch:           # shorten lines that do not fit the time
            tries = 0
            while over(unit) and tries < args.shorten_tries:
                tries += 1
                too_long = "; ".join(f"{b['ru']!r} is {len(b['ru'])} chars, limit {b['budget']}" for b in over(unit))
                note = (f"The translation of the item below was too long: {too_long}. "
                        "Rewrite it shorter, same meaning and tone.\n\n")
                old = [b["ru"] for b in unit]
                try:
                    got = ask([(0, unit)], done, note).get("U0")
                except Exception as e:
                    print(f"shorten request failed for {unit[0]['line_id']}: {e}")
                    break
                for b in unit:
                    b["attempts"] += 1
                if not apply(unit, got) or sum(len(b["ru"]) - b["budget"] > 0 for b in unit) > len(
                        [1 for b, o in zip(unit, old) if len(o) > b["budget"]]):
                    for b, o in zip(unit, old):    # the retry did not help: keep the previous wording
                        b["ru"] = o
                    break
        for _, unit in batch:
            done.extend(unit)
        print(f"{len(done)}/{len(lines)}", flush=True)

    with open(args.output, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["line_id", "start", "end", "character", "en", "ru", "budget_chars", "ru_chars", "over_budget", "attempts", "model"])
        for d in done:
            w.writerow([d["line_id"], d["start"], d["end"], d["character"], d["en"], d["ru"], d["budget"], len(d["ru"]),
                        int(len(d["ru"]) > d["budget"]), d["attempts"], args.model])
    over = sum(len(d["ru"]) > d["budget"] for d in done)
    missing = sum(not d["ru"] for d in done)
    print(f"done in {time.time() - started:.0f} s: {len(done)} lines, {over} over budget, {missing} missing -> {args.output}")


if __name__ == "__main__":
    main()
