#!/usr/bin/env python3
"""Does grouping long turns first and attaching short turns afterwards beat flat grouping?

Scores scene 1 (manual reference, two ASR runs) and scene 3 (blind labels) with two voice models.
Scene 3 embeddings come from the saved clips, so no scene 3 audio file is needed.

    python scripts/supravoice_two_stage_study.py --models-dir models\\sherpa
"""
import argparse, json, re, statistics, subprocess, sys
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf
from scipy.signal import resample_poly

from supravoice_embedding_benchmark import SCENE1, bcubed, embed, load_16k
from supravoice_word_turn_diarize import cluster, cluster_two_stage, turns_from_words

MODELS = ["3dspeaker_speech_eres2net_sv_en_voxceleb_16k", "wespeaker_en_voxceleb_resnet34_LM"]
SENS = Path("results/word_turn_diarization/sensitivity")
SCENE3 = Path("results/scene3")
VARIANTS = {"flat0.75": (0.75, 0), "flat0.80": (0.80, 0)}
for t in (0.75, 0.80):
    for short in (0.8, 1.0, 1.5):
        VARIANTS[f"two{t:.2f}_short{short}"] = (t, short)


def scene3():
    rows = [re.match(r'^T(\d+)\s*\[([\d.]+)-([\d.]+)\]\s*".*"\s*=>\s*(.*)$', l)
            for l in (SCENE3 / "scene3_labels.txt").read_text(encoding="utf-8-sig").splitlines()]
    rows = [m for m in rows if m]
    return [(int(m[1]), float(m[2]), float(m[3])) for m in rows], np.array([m[4].strip() for m in rows])


def clip_audio(i, start, end):
    x, sr = sf.read(SCENE3 / "clips" / f"T{i:03d}.wav", dtype="float32")
    offset = int(min(0.15, start) * sr)  # the clip carries up to 0.15 s of padding before the turn
    x = x[offset:offset + int((end - start) * sr)]
    return resample_poly(x, 16000, sr).astype("float32") if sr != 16000 else x


def embed_clip(ex, x):
    stream = ex.create_stream()
    stream.accept_waveform(16000, x)
    stream.input_finished()
    v = np.asarray(ex.compute(stream), dtype="float64")
    return v / np.linalg.norm(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    audio1 = load_16k(SCENE1)
    asr = {"win": SENS / "words_parakeet_windows_run.json", "lin": SENS / "words_parakeet_linux_run.json"}
    turns3, labels3 = scene3()
    out = SENS / "two_stage_rttm"
    out.mkdir(exist_ok=True)
    scores, predictions = {}, []
    for model in MODELS:
        ex = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(Path(args.models_dir) / f"{model}.onnx"), num_threads=args.threads))
        e3 = np.stack([embed_clip(ex, clip_audio(i, s, e)) for i, s, e in turns3])
        d3 = np.array([e - s for _, s, e in turns3])
        for name, (t, short) in VARIANTS.items():
            p, _ = cluster_two_stage(e3, d3, t, short)
            scores[(model, "s3", name)] = (bcubed(p, labels3), len(set(p)))
        for tag, path in asr.items():
            words = json.loads(path.read_text(encoding="utf-8"))
            turns = [x for x in turns_from_words(words, 0.3, True) if x[1] - x[0] >= 0.3]
            e1 = np.stack([embed(ex, audio1, s, e) for s, e in turns])
            d1 = np.array([e - s for s, e in turns])
            for name, (t, short) in VARIANTS.items():
                p, _ = cluster_two_stage(e1, d1, t, short)
                rttm = out / f"{model[:10]}_{tag}_{name}.rttm"
                rttm.write_text("".join(
                    f"SPEAKER fmv_0200_channel03_full 1 {s:.3f} {e - s:.3f} <NA> <NA> speaker_{k} <NA> <NA>\n"
                    for (s, e), k in zip(turns, p)), encoding="utf-8")
                predictions += ["--prediction", f"{model}|s1{tag}|{name}={rttm}"]
    metrics = SENS / "two_stage_metrics.json"
    subprocess.run([sys.executable, "scripts/supravoice_evaluate_diarization.py", "--output", str(metrics)]
                   + predictions, check=True, stdout=subprocess.DEVNULL)
    systems = json.loads(metrics.read_text(encoding="utf-8"))["systems"]
    for model in MODELS:
        for tag in asr:
            for name in VARIANTS:
                v = systems[f"{model}|s1{tag}|{name}"]
                scores[(model, f"s1{tag}", name)] = (
                    v["end_to_end_unassigned_as_singletons"]["b_cubed"]["f1"], v["predicted_cluster_count"])
    cols = [(m, s) for m in MODELS for s in ("s1win", "s1lin", "s3")]
    print(f"{'variant':20}" + "".join(f"{m[:8]}/{s:>6}   " for m, s in cols))
    for name in VARIANTS:
        print(f"{name:20}" + "".join(f"{scores[(m, s, name)][0]:8.3f}/{scores[(m, s, name)][1]:<3d}  " for m, s in cols))
    print("\nmean B3 over the six columns / worst column")
    for name in VARIANTS:
        v = [scores[(m, s, name)][0] for m, s in cols]
        print(f"{name:20} {statistics.mean(v):.3f}  {min(v):.3f}")
    print("\nreal speakers: scene 1 = 9, scene 3 = 6")


if __name__ == "__main__":
    main()
