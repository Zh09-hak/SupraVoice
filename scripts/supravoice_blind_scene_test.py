#!/usr/bin/env python3
"""Blind test of the automatic pipeline on a new scene.

Step 1 `make`: runs the pipeline with FIXED settings, then writes
    <out>/<scene>_labels.txt   one line per turn, for you to fill in (no model answer shown)
    <out>/clips/T001.wav ...   short clips to listen to
    <out>/<scene>_prediction.rttm   the model's answer (do not open it before labeling)
Step 2 `score`: reads your filled labels and scores the prediction.

    python scripts/supravoice_blind_scene_test.py make --wav <scene.wav> ^
        --asr-dir models\\sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8 ^
        --model models\\sherpa\\3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx --out results\\scene3
    python scripts/supravoice_blind_scene_test.py score --out results\\scene3 --scene scene3
"""
import argparse, csv, json, re, subprocess, sys
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf

from supravoice_embedding_benchmark import embed, load_16k
from supravoice_word_turn_diarize import cluster_two_stage, parakeet_words, turns_from_words

# Settings frozen before the scene was seen. Do not tune them on the new scene.
THRESHOLD, PAUSE, MIN_SECONDS, SHORT_SECONDS = 0.75, 0.3, 0.3, 0.8
HEADER = """# Впиши имя говорящего после "=>" в каждой строке (в Блокноте, сохрани файл).
# Имена пиши одинаково везде (например Danny, а не danny и не Дэнни).
# MIX  = в этой реплике говорят двое или больше.
# SKIP = это не речь (шум, музыка, смех без слов, радио).
# Слушай файлы из папки clips. Результат модели не открывай до конца разметки.
"""
LINE = re.compile(r"^(T\d+)\s*\[([\d.]+)-([\d.]+)\]\s*(.*?)\s*=>\s*(.*?)\s*$")


def words_text(words, start, end):
    return " ".join(w["word"] for w in words if start - 0.05 <= w["start"] < end + 0.05)


def make(args):
    out = Path(args.out)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    scene = args.scene or Path(args.wav).stem
    audio = load_16k(args.wav)
    words = parakeet_words(audio, args.asr_dir, args.threads)
    turns = [t for t in turns_from_words(list(words), PAUSE, True) if t[1] - t[0] >= MIN_SECONDS]
    ex = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=args.model, num_threads=args.threads))
    emb = np.stack([embed(ex, audio, s, e) for s, e in turns])
    groups, _ = cluster_two_stage(emb, np.array([e - s for s, e in turns]), THRESHOLD, SHORT_SECONDS)

    (out / f"{scene}_prediction.rttm").write_text("".join(
        f"SPEAKER {scene} 1 {s:.3f} {e - s:.3f} <NA> <NA> speaker_{g} <NA> <NA>\n"
        for (s, e), g in zip(turns, groups)), encoding="utf-8")
    (out / f"{scene}_words.json").write_text(json.dumps(words, ensure_ascii=False, indent=1), encoding="utf-8")

    raw, sr = sf.read(args.wav, dtype="float32")
    if raw.ndim > 1:
        raw = raw.mean(axis=1)
    lines = [HEADER]
    for i, (s, e) in enumerate(turns, 1):
        tid = f"T{i:03d}"
        sf.write(out / "clips" / f"{tid}.wav", raw[int(max(0, s - 0.15) * sr):int((e + 0.15) * sr)], sr)
        lines.append(f'{tid} [{s:.2f}-{e:.2f}] "{words_text(words, s, e)}" =>')
    (out / f"{scene}_labels.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(turns)} turns, {len(set(groups))} groups found by the model")
    print(f"Fill in: {out / (scene + '_labels.txt')}   clips: {out / 'clips'}")


def score(args):
    out = Path(args.out)
    labels_path = out / f"{args.scene}_labels.txt"
    rows, empty, other = [], [], {"MIX": 0, "SKIP": 0}
    for number, text in enumerate(labels_path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not text.strip() or text.startswith("#"):
            continue
        m = LINE.match(text)
        if not m:
            sys.exit(f"Line {number} is not in the expected format: {text[:80]}")
        tid, start, end, spoken, name = m.groups()
        if not name:
            empty.append(tid)
        elif name.upper() in other:
            other[name.upper()] += 1
        else:
            rows.append((tid, float(start), float(end), spoken.strip('"'), name))
    if empty:
        sys.exit(f"{len(empty)} turns still have no label, e.g. {', '.join(empty[:8])}")
    names = sorted({r[4] for r in rows})
    counts = {n: sum(r[4] == n for r in rows) for n in names}
    print("speakers found in your labels:", counts)

    reference = out / f"{args.scene}_reference.csv"
    with reference.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["utterance_id", "source_transcript_line", "character_ids", "character_names", "reference_type",
                    "text_manual", "start", "end", "manual_token_count", "matched_token_count", "token_coverage",
                    "mean_alignment_score", "alignment_status", "source_segment_ids"])
        for tid, s, e, spoken, name in rows:
            w.writerow([tid, "", name, name, "single_speaker_speech", spoken, s, e, "", "", "", "",
                        "manual_verified", ""])
    metrics = out / f"{args.scene}_metrics.json"
    subprocess.run([sys.executable, "scripts/supravoice_evaluate_diarization.py", "--reference", str(reference),
                    "--prediction", f"{args.scene}={out / (args.scene + '_prediction.rttm')}",
                    "--output", str(metrics)], check=True, stdout=subprocess.DEVNULL)
    v = json.loads(metrics.read_text(encoding="utf-8"))["systems"][args.scene]
    e2e, cond = v["end_to_end_unassigned_as_singletons"], v["conditional"]
    total = len(rows) + other["MIX"] + other["SKIP"]
    print(f"\nturns total {total}: scored {len(rows)}, mixed speakers {other['MIX']}, not speech {other['SKIP']}")
    print(f"mixed-speaker turns: {other['MIX'] / max(total, 1):.1%} (segmentation failures, not scored below)")
    print(f"groups found {v['predicted_cluster_count']} vs {len(names)} real speakers")
    print(f"B3 F1 end-to-end {e2e['b_cubed']['f1']:.3f}  (precision {e2e['b_cubed']['precision']:.2f}, "
          f"recall {e2e['b_cubed']['recall']:.2f})   pairwise F1 {e2e['pairwise']['f1']:.3f}")
    print("per character (what group each of your labels landed in):")
    for name, groups in v["per_character_confusion"].items():
        print(f"  {name}: {groups}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--wav", required=True)
    m.add_argument("--asr-dir", required=True)
    m.add_argument("--model", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--scene")
    m.add_argument("--threads", type=int, default=4)
    s = sub.add_parser("score")
    s.add_argument("--out", required=True)
    s.add_argument("--scene", required=True)
    args = ap.parse_args()
    make(args) if args.cmd == "make" else score(args)


if __name__ == "__main__":
    main()
