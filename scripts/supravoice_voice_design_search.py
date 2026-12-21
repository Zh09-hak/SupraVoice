#!/usr/bin/env python3
"""Find, for each character, the VoxCPM2 voice description that sounds most like the character. No cloning, no training.

VoxCPM2 can create a voice from a text description put in parentheses before the text, for example
"(A middle-aged man, deep and raspy voice)Привет." Its Russian is clean (no English accent), but an English reference
recording leaks accent when cloned. Here a list of descriptions is tried for every character; each result is scored by
voice similarity to the character's reference clip (ERes2Net) and by Russian intelligibility (GigaAM). The best
description per character is then used for all test lines of that character.

    python scripts\\supravoice_voice_design_search.py --cli C:\\audiocpp\\audiocpp_cli.exe ^
        --model C:\\audiocpp\\models\\VoxCPM2-GGUF\\voxcpm2-q8_0.gguf ^
        --asr-dir models\\sherpa-onnx-nemo-transducer-giga-am-v3-russian-2025-12-16 ^
        --embedding models\\sherpa\\3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx

Search output: results/tts_eval/design_search/ (ranking.csv, best.json). Final lines: results/tts_eval/voxcpm2_design_best/.
Use --limit-descriptions 3 --lines-per-voice 1 for a quick check. Takes a while on the full list.
"""
import argparse, csv, itertools, json, subprocess, sys
from pathlib import Path

import numpy as np
import sherpa_onnx

from supravoice_tts_benchmark import SR, edit_distance, load, norm_text

FEMALE = {"Cassandra"}
AGES = ["young adult", "middle-aged", "older"]
TIMBRES = ["deep warm", "deep raspy gravelly", "smooth calm", "sharp tense", "nasal sarcastic"]
FEMALE_TIMBRES = ["low smoky", "warm calm", "sharp tense", "bright"]


def descriptions(gender):
    word = "man" if gender == "male" else "woman"
    timbres = TIMBRES if gender == "male" else FEMALE_TIMBRES
    return [f"A {age} {word}, {timbre} voice" for age, timbre in itertools.product(AGES, timbres)]


def synth(cli, model, backend, text, out, timeout):
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [cli, "--task", "tts", "--family", "voxcpm2", "--model", model, "--backend", backend, "--text", text, "--out", str(out)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0 or not out.exists():
        with open(out.parent / "_errors.log", "a", encoding="utf-8") as log:
            log.write(f"=== {out.name}\ncommand: {' '.join(cmd)}\n{p.stdout}\n{p.stderr}\n")
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--asr-dir", required=True)
    ap.add_argument("--embedding", required=True)
    ap.add_argument("--backend", default="vulkan")
    ap.add_argument("--eval-dir", default="results/tts_eval")
    ap.add_argument("--lines-per-voice", type=int, default=2)
    ap.add_argument("--limit-descriptions", type=int)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--skip-final", action="store_true")
    args = ap.parse_args()

    base = Path(args.eval_dir)
    lines = list(csv.DictReader(open(base / "lines.csv", encoding="utf-8-sig")))
    refs = {r["character"]: r for r in csv.DictReader(open(base / "refs.csv", encoding="utf-8-sig"))}
    a = Path(args.asr_dir)
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(a / "encoder.int8.onnx"), decoder=str(a / "decoder.onnx"), joiner=str(a / "joiner.onnx"),
        tokens=str(a / "tokens.txt"), model_type="nemo_transducer", num_threads=args.threads)
    ex = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=args.embedding, num_threads=args.threads))

    def embed(x):
        s = ex.create_stream()
        s.accept_waveform(SR, x)
        s.input_finished()
        v = np.asarray(ex.compute(s), dtype="float64")
        return v / np.linalg.norm(v)

    def cer(path, text):
        s = rec.create_stream()
        s.accept_waveform(SR, np.concatenate([load(path), np.zeros(SR, dtype="float32")]))
        rec.decode_stream(s)
        ref, hyp = "".join(norm_text(text)), "".join(norm_text(s.result.text))
        return edit_distance(list(hyp), list(ref)) / max(len(ref), 1)

    ref_emb = {c: embed(load(base / r["ref_wav"])) for c, r in refs.items()}
    out_dir = base / "design_search"
    ranking, best = [], {}
    for who in refs:
        gender = "female" if who in FEMALE else "male"
        own = [l for l in lines if l["character"] == who] or lines
        probe = sorted(own, key=lambda l: float(l["orig_seconds"]))[-args.lines_per_voice:]
        scored = []
        for d_idx, desc in enumerate(descriptions(gender)[: args.limit_descriptions]):
            sims, cers = [], []
            for ln in probe:
                wav = out_dir / who.replace(" ", "_") / f"d{d_idx:02d}_{ln['line_id']}.wav"
                if not wav.exists() and not synth(args.cli, args.model, args.backend, f"({desc}){ln['text_ru']}", wav, args.timeout):
                    continue
                sims.append(float(embed(load(wav)) @ ref_emb[who]))
                cers.append(cer(wav, ln["text_ru"]))
            if sims:
                scored.append((float(np.mean(sims)), float(np.mean(cers)), desc))
                ranking.append([who, desc, f"{np.mean(sims):.3f}", f"{np.mean(cers):.3f}"])
                print(f"{who:14} {desc:38} similarity {np.mean(sims):.2f}  CER {np.mean(cers):.0%}", flush=True)
        ok = [s for s in scored if s[1] <= 0.15] or scored          # prefer descriptions the recognizer understands
        if ok:
            best[who] = max(ok)[2]
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "ranking.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["character", "description", "similarity_to_reference", "cer"])
        w.writerows(sorted(ranking, key=lambda r: (r[0], -float(r[2]))))
    (out_dir / "best.json").write_text(json.dumps(best, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nbest description per character:")
    for who, desc in best.items():
        print(f"  {who}: {desc}")
    if args.skip_final:
        return
    final = base / "voxcpm2_design_best"
    made = 0
    for ln in lines:
        desc = best.get(ln["character"])
        wav = final / f"{ln['line_id']}.wav"
        if desc and not wav.exists() and synth(args.cli, args.model, args.backend, f"({desc}){ln['text_ru']}", wav, args.timeout):
            made += 1
    print(f"\nfinal lines: {len(list(final.glob('*.wav')))}/{len(lines)} in {final} (new: {made})")


if __name__ == "__main__":
    main()
