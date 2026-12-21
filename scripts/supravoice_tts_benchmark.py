#!/usr/bin/env python3
"""Score voice-cloning TTS models on the test set from supravoice_make_tts_eval_set.py.

Put each model's output in results/tts_eval/<model_name>/<line_id>.wav (for example scene3_L001.wav), made from
lines.csv and the reference clip in refs/. Then:

    python scripts/supravoice_tts_benchmark.py ^
        --asr-dir models\\sherpa-onnx-nemo-transducer-giga-am-v3-russian-2025-12-16 ^
        --embedding models\\sherpa\\3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx

Automatic scores, per model:
  CER / WER   a Russian speech recognizer listens to the result and compares with the text (is it intelligible)
  speaker ID  does the result sound closest to the right character among the references (voice kept)
  duration    generated speech time / original line time (does it fit)
They do not judge naturalness or emotion. For that the script also writes a blind listening sheet with shuffled,
renamed copies of the audio, so you rate files without knowing the model. russian_accent_1to5: 5 = sounds like a
native Russian speaker, 1 = strong foreign accent.
"""
import argparse, csv, json, random, re, shutil
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000


def load(path):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return resample_poly(x, SR, sr).astype("float32") if sr != SR else x


def norm_text(s):
    s = s.replace("\u0301", "").replace("+", "").lower().replace("ё", "е")
    return re.sub(r"[^а-яa-z0-9 ]+", " ", s).split()


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[len(b)]


def speech_seconds(x, floor=0.02):
    idx = np.where(np.abs(x) > floor)[0]
    return (idx[-1] - idx[0]) / SR if len(idx) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default="results/tts_eval")
    ap.add_argument("--asr-dir", required=True, help="GigaAM v3 Russian folder (encoder.int8.onnx, decoder.onnx, ...)")
    ap.add_argument("--embedding", required=True, help="ERes2Net speaker model .onnx")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--blind-lines", type=int, default=8,
                    help="how many of the test lines go into the blind listening sheet (0 = all)")
    ap.add_argument("--only", nargs="+", help="score only these model folders")
    args = ap.parse_args()
    base = Path(args.eval_dir)

    lines = list(csv.DictReader(open(base / "lines.csv", encoding="utf-8-sig")))
    refs = {r["character"]: r for r in csv.DictReader(open(base / "refs.csv", encoding="utf-8-sig"))}
    a = Path(args.asr_dir)
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(a / "encoder.int8.onnx"), decoder=str(a / "decoder.onnx"), joiner=str(a / "joiner.onnx"),
        tokens=str(a / "tokens.txt"), model_type="nemo_transducer", num_threads=args.threads)
    ex = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=args.embedding, num_threads=args.threads))

    def embed(x):
        s = ex.create_stream()
        s.accept_waveform(SR, x)
        s.input_finished()
        v = np.asarray(ex.compute(s), dtype="float64")
        return v / np.linalg.norm(v)

    ref_emb = {c: embed(load(base / r["ref_wav"])) for c, r in refs.items()}
    names = sorted(ref_emb)
    models = sorted(p.name for p in base.iterdir() if p.is_dir() and p.name not in ("refs", "blind"))
    if args.only:
        models = [m for m in models if m in args.only]
    rows, summary = [], {}
    for model in models:
        errs_c = errs_w = n_c = n_w = hits = made = 0
        own, margin, ratios = [], [], []
        for ln in lines:
            wav = base / model / f"{ln['line_id']}.wav"
            if not wav.exists():
                continue
            x = load(wav)
            made += 1
            s = rec.create_stream()
            s.accept_waveform(SR, np.concatenate([x, np.zeros(SR, dtype="float32")]))
            rec.decode_stream(s)
            hyp, ref = norm_text(s.result.text), norm_text(ln["text_ru"])
            ec, ew = edit_distance(list("".join(hyp)), list("".join(ref))), edit_distance(hyp, ref)
            errs_c, n_c, errs_w, n_w = errs_c + ec, n_c + len("".join(ref)), errs_w + ew, n_w + len(ref)
            e = embed(x)
            sims = {c: float(e @ v) for c, v in ref_emb.items()}
            right = ln["character"]
            others = [v for c, v in sims.items() if c != right]
            hits += max(sims, key=sims.get) == right
            own.append(sims[right])
            margin.append(sims[right] - max(others))
            ratio = speech_seconds(x) / float(ln["orig_seconds"])
            ratios.append(ratio)
            rows.append([model, ln["line_id"], ln["character"], f"{ec / max(len(''.join(ref)), 1):.2f}", f"{ew / max(len(ref), 1):.2f}",
                         max(sims, key=sims.get), f"{sims[right]:.2f}", f"{ratio:.2f}", s.result.text])
        if made:
            r = np.array(ratios)
            summary[model] = dict(lines=made, cer=errs_c / n_c, wer=errs_w / n_w, speaker_top1=hits / made,
                                  own_sim=float(np.mean(own)), margin=float(np.mean(margin)),
                                  dur_median=float(np.median(r)), over_115=float((r > 1.15).mean()), under_085=float((r < 0.85).mean()))
    with open(base / "scores_per_line.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "line_id", "character", "cer", "wer", "closest_voice", "sim_to_own", "duration_ratio", "heard_text"])
        w.writerows(rows)
    (base / "scores.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"{len(lines)} test lines, {len(names)} reference voices ({', '.join(names)}); chance for speaker ID = {1 / len(names):.0%}")
    print(f"{'model':28}{'lines':>6}{'CER':>7}{'WER':>7}{'voice ID':>10}{'own sim':>9}{'margin':>8}{'dur x':>7}{'>1.15':>7}{'<0.85':>7}")
    for m, s in sorted(summary.items(), key=lambda kv: kv[1]["cer"]):
        print(f"{m[:28]:28}{s['lines']:6d}{s['cer']:7.1%}{s['wer']:7.1%}{s['speaker_top1']:10.0%}{s['own_sim']:9.2f}{s['margin']:8.2f}"
              f"{s['dur_median']:7.2f}{s['over_115']:7.0%}{s['under_085']:7.0%}")

    # blind listening sheet: shuffled copies with neutral names
    if len(summary) >= 2:
        chosen = lines
        if args.blind_lines and args.blind_lines < len(lines):     # evenly spread lines, same for every model
            chosen = [lines[round(i * (len(lines) - 1) / (args.blind_lines - 1))] for i in range(args.blind_lines)]
        random.Random(args.seed).shuffle(rows := [(m, ln) for m in summary for ln in chosen if (base / m / f"{ln['line_id']}.wav").exists()])
        (base / "blind").mkdir(exist_ok=True)
        key, sheet = {}, []
        for i, (m, ln) in enumerate(rows, 1):
            code = f"clip_{i:03d}"
            shutil.copy(base / m / f"{ln['line_id']}.wav", base / "blind" / f"{code}.wav")
            key[code] = {"model": m, "line_id": ln["line_id"]}
            sheet.append([code, ln["line_id"], ln["character"], ln["text_ru"], "", "", "", "", ""])
        sheet.sort(key=lambda r: (r[1], r[0]))      # same line next to each other, models unlabeled
        with open(base / "listening_sheet.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["clip", "line_id", "character", "text_ru", "russian_accent_1to5", "natural_1to5", "voice_match_1to5", "emotion_fit_1to5", "notes"])
            w.writerows(sheet)
        (base / "blind_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
        print(f"\nblind sheet: {base / 'listening_sheet.csv'} ({len(rows)} clips in {base / 'blind'}). Do not open blind_key.json before rating.")


if __name__ == "__main__":
    main()
