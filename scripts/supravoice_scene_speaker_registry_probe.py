from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torchaudio

MODEL_ID = "iic/speech_ecapa-tdnn_sv_en_voxceleb_16k"
MODEL_REVISION = "v1.0.1"
CHECKPOINT_NAME = "ecapa_tdnn.bin"
SAMPLE_RATE = 16000
DEFAULT_OFFSETS = {
    "part01": 0.0,
    "part02": 170.0,
    "part03": 240.0,
    "part04": 330.0,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Build diagnostic ECAPA speaker prototypes from independent NeMo RTTM "
            "parts. This script does not automatically merge speaker identities."
        )
    )
    parser.add_argument("--wav", required=True, help="Original full-length WAV")
    parser.add_argument("--rttm-dir", required=True, help="Folder containing part01.rttm ... part04.rttm")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--speakerlab-root",
        default=r"C:\SupraVoice_Benchmark\tools\3D-Speaker",
    )
    parser.add_argument("--model-cache", default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--min-anchor-seconds", type=float, default=1.50)
    parser.add_argument("--context-seconds", type=float, default=0.03)
    parser.add_argument(
        "--max-overlap-to-keep",
        type=float,
        default=0.10,
        help="Reject anchor turns overlapping another local speaker by more than this many seconds",
    )
    return parser.parse_args()


def read_audio(path: Path) -> torch.Tensor:
    audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    if audio.size == 0:
        raise RuntimeError("Decoded source audio is empty.")
    mono = audio.mean(axis=1)
    waveform = torch.from_numpy(mono.copy())
    if sample_rate != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(
            waveform, orig_freq=int(sample_rate), new_freq=SAMPLE_RATE
        )
    return waveform.unsqueeze(0).contiguous()


def parse_rttm_file(path: Path, part_name: str, offset: float, audio_duration: float):
    if not path.is_file():
        raise FileNotFoundError(f"Missing RTTM file: {path}")

    turns: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 8 or fields[0].upper() != "SPEAKER":
            raise ValueError(f"Invalid RTTM row at {path}:{line_no}: {raw_line}")
        try:
            local_start = float(fields[3])
            duration = float(fields[4])
        except ValueError as exc:
            raise ValueError(f"Invalid RTTM time at {path}:{line_no}: {raw_line}") from exc
        local_end = local_start + duration
        abs_start = max(0.0, local_start + offset)
        abs_end = min(audio_duration, local_end + offset)
        if not np.isfinite(abs_start + abs_end) or abs_end <= abs_start:
            continue
        speaker = fields[7]
        turns.append({
            "part": part_name,
            "local_speaker": speaker,
            "local_start": local_start,
            "local_end": local_end,
            "start": abs_start,
            "end": abs_end,
            "duration": abs_end - abs_start,
            "rttm_file": str(path),
            "line": line_no,
            "cluster_key": f"{part_name}/{speaker}",
        })
    return turns


def mark_overlapping_turns(turns: list[dict[str, Any]]):
    by_part: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for turn in turns:
        by_part[turn["part"]].append(turn)

    for part_turns in by_part.values():
        part_turns.sort(key=lambda x: (x["start"], x["end"]))
        for turn in part_turns:
            max_overlap = 0.0
            for other in part_turns:
                if other is turn:
                    continue
                if other["start"] >= turn["end"]:
                    break
                if other["end"] <= turn["start"]:
                    continue
                overlap = min(turn["end"], other["end"]) - max(turn["start"], other["start"])
                if overlap > max_overlap:
                    max_overlap = overlap
            turn["max_same_part_overlap_seconds"] = max_overlap


def build_ecapa(speakerlab_root: Path, model_cache: str | None, device: torch.device):
    sys.path.insert(0, str(speakerlab_root))
    from speakerlab.utils.config import Config
    from speakerlab.utils.builder import build
    from speakerlab.utils.utils import download_model_from_modelscope

    model_dir = Path(download_model_from_modelscope(MODEL_ID, MODEL_REVISION, model_cache))
    checkpoint = model_dir / CHECKPOINT_NAME
    if not checkpoint.is_file():
        raise FileNotFoundError(f"ECAPA checkpoint not found: {checkpoint}")

    conf = {
        "embedding_model": {
            "obj": "speakerlab.models.ecapa_tdnn.ECAPA_TDNN.ECAPA_TDNN",
            "args": {
                "input_size": 80,
                "lin_neurons": 192,
                "channels": [1024, 1024, 1024, 1024, 3072],
            },
        },
        "feature_extractor": {
            "obj": "speakerlab.process.processor.FBank",
            "args": {"n_mels": 80, "sample_rate": SAMPLE_RATE, "mean_nor": True},
        },
    }
    config = Config(conf)
    feature_extractor = build("feature_extractor", config)
    embedding_model = build("embedding_model", config)
    state = torch.load(checkpoint, map_location="cpu")
    embedding_model.load_state_dict(state)
    embedding_model.eval().to(device)
    return feature_extractor, embedding_model


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise RuntimeError("ECAPA returned a zero-length embedding.")
    return (vector / norm).astype(np.float32)


def extract_one_embedding(
    turn: dict[str, Any],
    waveform: torch.Tensor,
    feature_extractor,
    embedding_model,
    device: torch.device,
    context_seconds: float,
) -> np.ndarray:
    left_time = max(0.0, turn["start"] - context_seconds)
    right_time = min(
        waveform.shape[1] / SAMPLE_RATE,
        turn["end"] + context_seconds,
    )
    left = max(0, int(round(left_time * SAMPLE_RATE)))
    right = min(waveform.shape[1], int(round(right_time * SAMPLE_RATE)))
    sample = waveform[0, left:right]
    if sample.numel() == 0:
        raise RuntimeError(f"Empty waveform crop for {turn['cluster_key']} at {turn['start']:.3f}s")

    # Batch size 1 avoids padding one utterance with repeated audio from another turn.
    batch_wav = sample.unsqueeze(0).unsqueeze(1).to(device)
    with torch.inference_mode():
        features = torch.vmap(feature_extractor)(batch_wav)
        embedding = embedding_model(features).detach().cpu().numpy()[0]
    return l2_normalize(np.asarray(embedding, dtype=np.float32))


def build_cluster_prototypes(
    turns: list[dict[str, Any]],
    waveform: torch.Tensor,
    feature_extractor,
    embedding_model,
    device: torch.device,
    min_anchor_seconds: float,
    context_seconds: float,
    max_overlap_to_keep: float,
):
    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for turn in turns:
        by_cluster[turn["cluster_key"]].append(turn)

    turn_embeddings: dict[str, np.ndarray] = {}
    cluster_rows: list[dict[str, Any]] = []
    prototypes: dict[str, np.ndarray] = {}

    all_anchor_turns = []
    for key, cluster_turns in by_cluster.items():
        for turn in cluster_turns:
            keep = (
                turn["duration"] >= min_anchor_seconds
                and turn.get("max_same_part_overlap_seconds", 0.0) <= max_overlap_to_keep
            )
            turn["embedding_status"] = "eligible" if keep else (
                "rejected_same_part_overlap"
                if turn.get("max_same_part_overlap_seconds", 0.0) > max_overlap_to_keep
                else "too_short_for_anchor"
            )
            if keep:
                all_anchor_turns.append(turn)

    print(f"Extracting ECAPA embeddings from {len(all_anchor_turns)} anchor turns...")
    for index, turn in enumerate(all_anchor_turns, 1):
        emb = extract_one_embedding(
            turn, waveform, feature_extractor, embedding_model, device, context_seconds
        )
        turn_embeddings[f"{turn['cluster_key']}|{turn['start']:.3f}-{turn['end']:.3f}"] = emb
        turn["embedding_key"] = f"{turn['cluster_key']}|{turn['start']:.3f}-{turn['end']:.3f}"
        if index == 1 or index % 10 == 0 or index == len(all_anchor_turns):
            print(f"  embeddings: {index}/{len(all_anchor_turns)}")

    for key, cluster_turns in sorted(by_cluster.items()):
        eligible = [t for t in cluster_turns if t.get("embedding_status") == "eligible"]
        matrix = [turn_embeddings[t["embedding_key"]] for t in eligible]
        if matrix:
            weights = np.asarray([min(t["duration"], 4.0) for t in eligible], dtype=np.float32)
            centroid = np.average(np.stack(matrix), axis=0, weights=weights)
            centroid = l2_normalize(centroid)
            prototypes[key] = centroid
            within = np.asarray([float(np.dot(v, centroid)) for v in matrix], dtype=np.float32)
            cohesion_median = float(np.median(within))
            cohesion_min = float(np.min(within))
        else:
            cohesion_median = None
            cohesion_min = None

        cluster_rows.append({
            "cluster_key": key,
            "part": cluster_turns[0]["part"],
            "local_speaker": cluster_turns[0]["local_speaker"],
            "turn_count": len(cluster_turns),
            "total_rttm_speech_seconds": round(sum(t["duration"] for t in cluster_turns), 3),
            "eligible_anchor_count": len(eligible),
            "rejected_short_count": sum(t.get("embedding_status") == "too_short_for_anchor" for t in cluster_turns),
            "rejected_overlap_count": sum(t.get("embedding_status") == "rejected_same_part_overlap" for t in cluster_turns),
            "prototype_available": bool(matrix),
            "within_cluster_cosine_median": round(cohesion_median, 4) if cohesion_median is not None else None,
            "within_cluster_cosine_min": round(cohesion_min, 4) if cohesion_min is not None else None,
        })

    return prototypes, cluster_rows, turn_embeddings


def pairwise_cross_part(prototypes: dict[str, np.ndarray], cluster_rows: list[dict[str, Any]]):
    parts = {row["cluster_key"]: row["part"] for row in cluster_rows}
    keys = sorted(prototypes)
    matrix = np.eye(len(keys), dtype=np.float32)
    pairs = []
    for i, key_a in enumerate(keys):
        for j in range(i + 1, len(keys)):
            key_b = keys[j]
            similarity = float(np.dot(prototypes[key_a], prototypes[key_b]))
            matrix[i, j] = matrix[j, i] = similarity
            if parts[key_a] != parts[key_b]:
                pairs.append({
                    "cluster_a": key_a,
                    "cluster_b": key_b,
                    "cosine_similarity": round(similarity, 4),
                    "same_part": False,
                })
    pairs.sort(key=lambda item: item["cosine_similarity"], reverse=True)
    return keys, matrix, pairs


def find_cross_part_temporal_overlaps(turns: list[dict[str, Any]]):
    overlaps = []
    ordered = sorted(turns, key=lambda x: (x["start"], x["end"]))
    for i, a in enumerate(ordered):
        for b in ordered[i + 1:]:
            if b["start"] >= a["end"]:
                break
            if a["part"] == b["part"] or a["cluster_key"] == b["cluster_key"]:
                continue
            overlap = min(a["end"], b["end"]) - max(a["start"], b["start"])
            if overlap > 0:
                overlaps.append({
                    "cluster_a": a["cluster_key"],
                    "cluster_b": b["cluster_key"],
                    "part_a": a["part"],
                    "part_b": b["part"],
                    "overlap_start": round(max(a["start"], b["start"]), 3),
                    "overlap_end": round(min(a["end"], b["end"]), 3),
                    "overlap_seconds": round(overlap, 3),
                    "interpretation": "same original audio time appears in both overlapping chunks; strong direct stitching evidence if the labels cover the same speech turn",
                })
    return overlaps


def main():
    args = parse_args()
    if args.threads < 1:
        raise ValueError("--threads must be >= 1")
    if args.min_anchor_seconds < 1.0:
        raise ValueError("--min-anchor-seconds must be >= 1.0 for this diagnostic")

    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    wav_path = Path(args.wav)
    rttm_dir = Path(args.rttm_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading original audio...")
    waveform = read_audio(wav_path)
    audio_duration = waveform.shape[1] / SAMPLE_RATE
    print(f"Audio duration: {audio_duration:.3f} sec")

    turns: list[dict[str, Any]] = []
    for part_name, offset in DEFAULT_OFFSETS.items():
        path = rttm_dir / f"{part_name}.rttm"
        part_turns = parse_rttm_file(path, part_name, offset, audio_duration)
        print(f"{part_name}: {len(part_turns)} turns, offset={offset:.3f}s")
        turns.extend(part_turns)

    if not turns:
        raise RuntimeError("No RTTM speaker turns were parsed.")

    mark_overlapping_turns(turns)
    cluster_count = len({turn["cluster_key"] for turn in turns})
    print(f"Local speaker clusters across parts: {cluster_count}")

    print("Loading ECAPA-TDNN VoxCeleb model...")
    feature_extractor, embedding_model = build_ecapa(
        Path(args.speakerlab_root), args.model_cache, device
    )

    prototypes, cluster_rows, turn_embeddings = build_cluster_prototypes(
        turns,
        waveform,
        feature_extractor,
        embedding_model,
        device,
        args.min_anchor_seconds,
        args.context_seconds,
        args.max_overlap_to_keep,
    )

    keys, similarity_matrix, pairs = pairwise_cross_part(prototypes, cluster_rows)
    temporal_overlaps = find_cross_part_temporal_overlaps(turns)

    for turn in turns:
        turn["start"] = round(float(turn["start"]), 3)
        turn["end"] = round(float(turn["end"]), 3)
        turn["duration"] = round(float(turn["duration"]), 3)
        turn["max_same_part_overlap_seconds"] = round(
            float(turn.get("max_same_part_overlap_seconds", 0.0)), 3
        )

    summary = {
        "experiment": "scene_level_ecapa_cross_part_speaker_registry_probe",
        "source_audio": str(wav_path),
        "rttm_directory": str(rttm_dir),
        "embedding_model": MODEL_ID,
        "embedding_model_revision": MODEL_REVISION,
        "embedding_dimension": 192,
        "device": "cpu",
        "part_offsets_seconds": DEFAULT_OFFSETS,
        "local_cluster_count": cluster_count,
        "clusters_with_prototypes": len(prototypes),
        "rttm_turn_count_including_chunk_overlap_duplicates": len(turns),
        "anchor_min_seconds": args.min_anchor_seconds,
        "context_seconds": args.context_seconds,
        "max_overlap_to_keep_seconds": args.max_overlap_to_keep,
        "cluster_summaries": cluster_rows,
        "cross_part_similarity_pairs_sorted": pairs,
        "direct_cross_part_temporal_overlaps": temporal_overlaps,
        "important": (
            "Cosine similarity is a diagnostic ranking, not a validated identity probability. "
            "Do not automatically merge identities from a single threshold. Local speaker IDs "
            "are scoped to their RTTM part and are not globally meaningful. The direct overlap "
            "between part02/speaker_1 and part03/speaker_1 is evidence from repeated coverage "
            "of the same original audio interval."
        ),
    }

    prefix = output_dir / "scene_speaker_registry_probe"
    json_path = prefix.with_suffix(".summary.json")
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = prefix.with_suffix(".pairwise_similarity.csv")
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["cluster_a", "cluster_b", "cosine_similarity", "same_part"],
        )
        writer.writeheader()
        writer.writerows(pairs)

    matrix_path = prefix.with_suffix(".embeddings.npz")
    matrix = np.stack([prototypes[key] for key in keys]) if keys else np.empty((0, 192), dtype=np.float32)
    turn_keys = sorted(turn_embeddings)
    turn_matrix = (
        np.stack([turn_embeddings[key] for key in turn_keys])
        if turn_keys else np.empty((0, 192), dtype=np.float32)
    )
    np.savez_compressed(
        matrix_path,
        cluster_keys=np.asarray(keys, dtype=str),
        prototype_embeddings=matrix,
        turn_embedding_keys=np.asarray(turn_keys, dtype=str),
        turn_embeddings=turn_matrix,
    )

    turns_path = prefix.with_suffix(".turns.json")
    turns_path.write_text(json.dumps(turns, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n========== COMPLETE ==========")
    print(f"Local clusters: {cluster_count}")
    print(f"Clusters with prototypes: {len(prototypes)}")
    print(f"Anchor embeddings: {len(turn_embeddings)}")
    print(f"Cross-part pairs: {len(pairs)}")
    print(f"Direct cross-part temporal overlaps: {len(temporal_overlaps)}")
    print(f"Summary: {json_path}")
    print(f"Pairwise CSV: {csv_path}")
    print(f"Embeddings: {matrix_path}")
    print(f"Turns: {turns_path}")
    print("NOTE: no automatic global speaker merges were performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
