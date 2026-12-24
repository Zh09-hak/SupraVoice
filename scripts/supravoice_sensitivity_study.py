#!/usr/bin/env python3
"""How much does the end-to-end score move with the ASR text, voice model and threshold?

Reuses the turn cutting and clustering of supravoice_word_turn_diarize.py on scene 1.

    python scripts/supravoice_sensitivity_study.py --models-dir models\\sherpa ^
        --models 3dspeaker_speech_eres2net_sv_en_voxceleb_16k wespeaker_en_voxceleb_resnet34_LM
"""
import argparse, json, subprocess, sys
from pathlib import Path

import numpy as np
import sherpa_onnx

from supravoice_embedding_benchmark import SCENE1, embed, load_16k
from supravoice_word_turn_diarize import ALIGNMENT, cluster, turns_from_words, whisperx_words

SENS = Path("results/word_turn_diarization/sensitivity")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--models", nargs="+", required=True, help="model file names without .onnx")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.70, 0.75, 0.80, 0.85])
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    audio = load_16k(SCENE1)
    sources = {"whisperx": whisperx_words(ALIGNMENT)}
    for path in sorted(SENS.glob("words_*.json")):
        sources[path.stem.replace("words_", "")] = json.loads(path.read_text(encoding="utf-8"))
    out = SENS / "rttm"
    out.mkdir(exist_ok=True)
    predictions = []
    for model in args.models:
        ex = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(Path(args.models_dir) / f"{model}.onnx"), num_threads=args.threads))
        for src, words in sources.items():
            turns = [t for t in turns_from_words(list(words), 0.3, True) if t[1] - t[0] >= 0.3]
            emb = np.stack([embed(ex, audio, s, e) for s, e in turns])
            for threshold in args.thresholds:
                labels = cluster(emb, threshold)
                key = f"{model[:14]}|{src}|{threshold}"
                path = out / f"{model[:14]}_{src}_{int(threshold * 100)}.rttm"
                path.write_text("".join(
                    f"SPEAKER fmv_0200_channel03_full 1 {s:.3f} {e - s:.3f} <NA> <NA> speaker_{k} <NA> <NA>\n"
                    for (s, e), k in zip(turns, labels)), encoding="utf-8")
                predictions += ["--prediction", f"{key}={path}"]
        print(model, "done", flush=True)

    metrics = SENS / "metrics_rerun.json"
    subprocess.run([sys.executable, "scripts/supravoice_evaluate_diarization.py", "--output", str(metrics)]
                   + predictions, check=True, stdout=subprocess.DEVNULL)
    systems = json.loads(metrics.read_text(encoding="utf-8"))["systems"]
    print("\nend-to-end B3 F1 / clusters")
    for key, v in systems.items():
        e = v["end_to_end_unassigned_as_singletons"]["b_cubed"]
        print(f"{key:55} {e['f1']:.3f} / {v['predicted_cluster_count']}")


if __name__ == "__main__":
    main()
