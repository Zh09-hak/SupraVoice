#!/usr/bin/env python3
"""Compare speaker-embedding models on the manually verified SupraVoice data.

Segments come from the manual reference (oracle segmentation), so the scores
measure the voice model + clustering only, not VAD or turn detection.

Run from the repository root:
    pip install sherpa-onnx soundfile scipy numpy
    python scripts/supravoice_embedding_benchmark.py --models-dir models/sherpa
"""
import argparse, csv, json, time
from itertools import combinations
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.signal import resample_poly
from scipy.spatial.distance import squareform

SCENE1 = "samples/fmv_0200_channel03_full.wav"
SCENE2 = "results/cross_scene_validation/fmv_0620_a3_donovan_counterfeiter_0/fmv_0620_channel03.wav"
REFERENCE = "reference/fmv_0200_channel03_reference_candidates.csv"
ANCHORS = "reference/verified_cross_scene_enrollment_anchors.csv"
SR = 16000


def load_16k(path):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return resample_poly(x, SR, sr).astype("float32") if sr != SR else x


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def embed(extractor, audio, start, end):
    stream = extractor.create_stream()
    stream.accept_waveform(SR, audio[int(start * SR):int(end * SR)])
    stream.input_finished()
    v = np.asarray(extractor.compute(stream), dtype="float64")
    return v / np.linalg.norm(v)


def eer(sim, labels):
    same, diff = [], []
    for i, j in combinations(range(len(labels)), 2):
        (same if labels[i] == labels[j] else diff).append(sim[i, j])
    same, diff = np.array(same), np.array(diff)
    thresholds = np.unique(np.concatenate([same, diff]))
    frr = np.array([(same < t).mean() for t in thresholds])
    far = np.array([(diff >= t).mean() for t in thresholds])
    k = np.argmin(np.abs(frr - far))
    return float((frr[k] + far[k]) / 2)


def bcubed(pred, truth):
    p = np.mean([(truth[pred == pred[i]] == truth[i]).mean() for i in range(len(truth))])
    r = np.mean([(pred[truth == truth[i]] == pred[i]).mean() for i in range(len(truth))])
    return float(2 * p * r / (p + r))


def cluster_scores(sim, labels):
    dist = np.clip(1 - (sim + sim.T) / 2, 0, None)
    np.fill_diagonal(dist, 0)
    tree = linkage(squareform(dist, checks=False), method="average")
    truth = np.array(labels)
    # Known number of speakers (diagnostic only).
    k_true = len(set(labels))
    at_k = bcubed(fcluster(tree, k_true, criterion="maxclust"), truth)
    # Threshold sweep: unknown speaker count.
    sweep = {}
    for t in np.arange(0.30, 1.01, 0.01):
        pred = fcluster(tree, t, criterion="distance")
        sweep[round(float(t), 2)] = (bcubed(pred, truth), int(len(set(pred))))
    best_t = max(sweep, key=lambda t: sweep[t][0])
    return at_k, sweep, best_t


def cross_scene(emb, anchors):
    """Scene-1 enrollment -> scene-2 queries, with and without the true identity."""
    gallery = {}
    for a in anchors:
        if a["scene_id"] == "scene1":
            gallery.setdefault(a["character_id"], []).append(emb[a["anchor_id"]])
    protos = {c: np.mean(v, axis=0) / np.linalg.norm(np.mean(v, axis=0)) for c, v in gallery.items()}
    correct, best_wrong = [], []
    for a in anchors:
        if a["scene_id"] != "scene2":
            continue
        scores = {c: float(emb[a["anchor_id"]] @ p) for c, p in protos.items()}
        correct.append(scores.pop(a["character_id"]))
        best_wrong.append(max(scores.values()))
    correct, best_wrong = np.array(correct), np.array(best_wrong)
    return {
        "top1": int((correct > best_wrong).sum()), "queries": len(correct),
        "lowest_correct": float(correct.min()), "highest_wrong": float(best_wrong.max()),
        # Positive gap: one threshold accepts every known and rejects every unknown.
        "open_set_gap": float(correct.min() - best_wrong.max()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--out", default="results/embedding_benchmark")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    rows = [r for r in read_csv(REFERENCE)
            if r["reference_type"] == "single_speaker_speech" and r["alignment_status"] == "manual_verified"]
    anchors = read_csv(ANCHORS)
    audio = {"scene1": load_16k(SCENE1), "scene2": load_16k(SCENE2)}
    labels = [r["character_names"] for r in rows]
    durations = np.array([float(r["end"]) - float(r["start"]) for r in rows])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results, sims = {}, {}

    for path in sorted(Path(args.models_dir).glob("*.onnx")):
        name = path.stem
        started = time.time()
        ex = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(path), num_threads=args.threads))
        x = np.stack([embed(ex, audio["scene1"], float(r["start"]), float(r["end"])) for r in rows])
        a = {r["anchor_id"]: embed(ex, audio[r["source_key"]], float(r["start_seconds"]), float(r["end_seconds"]))
             for r in anchors}
        np.savez(out / f"{name}.npz", reference=x, **a)
        sims[name] = x @ x.T
        results[name] = {"seconds": round(time.time() - started, 1), "cross_scene": cross_scene(a, anchors)}
        print(name, "done", results[name]["seconds"], "s", flush=True)

    def score(sim):
        nn = sim - 2 * np.eye(len(rows))
        hit = np.array([labels[i] == labels[int(np.argmax(nn[i]))] for i in range(len(rows))])
        long = durations >= 1.5
        at_k, sweep, best_t = cluster_scores(sim, labels)
        return {
            "eer": eer(sim, labels),
            "nearest_neighbour_acc": float(hit.mean()),
            "nn_acc_short": float(hit[~long].mean()), "n_short": int((~long).sum()),
            "nn_acc_long": float(hit[long].mean()), "n_long": int(long.sum()),
            "bcubed_f1_known_k": at_k,
            "bcubed_f1_best_threshold": sweep[best_t][0],
            "best_threshold": best_t, "clusters_at_best": sweep[best_t][1],
        }

    for name, sim in sims.items():
        results[name].update(score(sim))
    (out / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\n{len(rows)} utterances, {len(set(labels))} characters")
    print(f"{'model':52} {'EER':>6} {'NN':>5} {'short':>6} {'long':>5} {'B3@9':>5} {'B3best':>6} {'K':>3} {'x-top1':>6} {'gap':>6}")
    for n, r in sorted(results.items(), key=lambda kv: kv[1]["eer"]):
        c = r["cross_scene"]
        print(f"{n[:52]:52} {r['eer']:6.3f} {r['nearest_neighbour_acc']:5.2f} {r['nn_acc_short']:6.2f} "
              f"{r['nn_acc_long']:5.2f} {r['bcubed_f1_known_k']:5.2f} {r['bcubed_f1_best_threshold']:6.2f} "
              f"{r['clusters_at_best']:3d} {c['top1']}/{c['queries']:<4} {c['open_set_gap']:6.3f}")


if __name__ == "__main__":
    main()
