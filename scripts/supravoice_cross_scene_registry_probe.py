from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from supravoice_scene_speaker_registry_probe import (
    MODEL_ID,
    MODEL_REVISION,
    build_ecapa,
    extract_one_embedding,
    read_audio,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare anonymous speaker clusters from a new scene with the saved "
            "ECAPA prototype gallery from the first scene. This is a ranked "
            "diagnostic only; it never merges speaker identities automatically."
        )
    )
    parser.add_argument("--wav", required=True, help="Mono WAV for the new scene")
    parser.add_argument("--rttm", required=True, help="Single-scene RTTM file")
    parser.add_argument(
        "--reference-prototypes-npz",
        required=True,
        help="First-scene NPZ created by supravoice_scene_speaker_registry_probe.py",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--speakerlab-root",
        default=r"C:\SupraVoice_Benchmark\tools\3D-Speaker",
    )
    parser.add_argument("--model-cache", default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--min-anchor-seconds", type=float, default=1.50)
    parser.add_argument("--context-seconds", type=float, default=0.03)
    parser.add_argument("--max-other-speaker-overlap", type=float, default=0.10)
    return parser.parse_args()


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise RuntimeError("Cannot normalize an empty or zero-length embedding.")
    return (vector / norm).astype(np.float32)


def read_single_scene_rttm(path: Path, audio_duration: float):
    if not path.is_file():
        raise FileNotFoundError(f"RTTM file not found: {path}")

    turns: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), 1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        fields = line.split()
        if len(fields) < 8 or fields[0].upper() != "SPEAKER":
            raise ValueError(f"Invalid RTTM row at {path}:{line_no}: {raw_line}")

        try:
            start = float(fields[3])
            duration = float(fields[4])
        except ValueError as exc:
            raise ValueError(
                f"Invalid RTTM time at {path}:{line_no}: {raw_line}"
            ) from exc

        end = start + duration
        start = max(0.0, start)
        end = min(audio_duration, end)
        if not np.isfinite(start + end) or end <= start:
            continue

        speaker = fields[7]
        if speaker in {"-1", "UNK", "unknown"}:
            continue

        turns.append({
            "turn_index": len(turns),
            "speaker": speaker,
            "cluster_key": f"scene2/{speaker}",
            "start": start,
            "end": end,
            "duration": end - start,
            "rttm_line": line_no,
        })

    if not turns:
        raise RuntimeError("No valid speaker turns were found in the RTTM file.")
    return turns


def mark_other_speaker_overlap(turns: list[dict[str, Any]]) -> None:
    ordered = sorted(turns, key=lambda item: (item["start"], item["end"]))
    for turn in ordered:
        maximum = 0.0
        for other in ordered:
            if other is turn:
                continue
            if other["start"] >= turn["end"]:
                break
            if other["end"] <= turn["start"]:
                continue
            if other["speaker"] == turn["speaker"]:
                continue
            overlap = min(turn["end"], other["end"]) - max(
                turn["start"], other["start"]
            )
            maximum = max(maximum, overlap)
        turn["max_other_speaker_overlap_seconds"] = maximum


def load_reference_gallery(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Reference prototype NPZ not found: {path}")

    with np.load(path, allow_pickle=False) as data:
        required = {"cluster_keys", "prototype_embeddings"}
        missing = required.difference(data.files)
        if missing:
            raise RuntimeError(
                f"Reference NPZ is missing arrays: {', '.join(sorted(missing))}"
            )
        keys = [str(value) for value in data["cluster_keys"].tolist()]
        embeddings = np.asarray(data["prototype_embeddings"], dtype=np.float32)

    if embeddings.ndim != 2 or embeddings.shape[0] != len(keys):
        raise RuntimeError("Reference cluster keys and prototype matrix do not match.")
    if embeddings.shape[1] != 192:
        raise RuntimeError(
            f"Expected 192-dimensional ECAPA embeddings, got {embeddings.shape[1]}."
        )
    if not keys:
        raise RuntimeError("Reference gallery contains no cluster prototypes.")

    normalized = np.stack([l2_normalize(row) for row in embeddings])
    return keys, normalized


def extract_scene2_prototypes(
    turns: list[dict[str, Any]],
    waveform: torch.Tensor,
    feature_extractor,
    embedding_model,
    device: torch.device,
    min_anchor_seconds: float,
    context_seconds: float,
    max_other_speaker_overlap: float,
):
    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for turn in turns:
        by_cluster[turn["cluster_key"]].append(turn)

    embeddings_by_turn: dict[str, np.ndarray] = {}
    prototypes: dict[str, np.ndarray] = {}
    summaries: list[dict[str, Any]] = []

    eligible_turns = []
    for turn in turns:
        keep = (
            turn["duration"] >= min_anchor_seconds
            and turn.get("max_other_speaker_overlap_seconds", 0.0)
            <= max_other_speaker_overlap
        )
        turn["embedding_status"] = "eligible" if keep else (
            "rejected_other_speaker_overlap"
            if turn.get("max_other_speaker_overlap_seconds", 0.0)
            > max_other_speaker_overlap
            else "too_short_for_anchor"
        )
        if keep:
            eligible_turns.append(turn)

    if not eligible_turns:
        raise RuntimeError(
            "No RTTM turns passed the anchor duration and overlap filters."
        )

    print(f"Extracting ECAPA embeddings from {len(eligible_turns)} anchor turns...")
    for index, turn in enumerate(eligible_turns, 1):
        embedding = extract_one_embedding(
            turn,
            waveform,
            feature_extractor,
            embedding_model,
            device,
            context_seconds,
        )
        key = f"{turn['cluster_key']}|{turn['start']:.3f}-{turn['end']:.3f}"
        turn["embedding_key"] = key
        embeddings_by_turn[key] = embedding
        if index == 1 or index % 10 == 0 or index == len(eligible_turns):
            print(f"  embeddings: {index}/{len(eligible_turns)}")

    for cluster_key, cluster_turns in sorted(by_cluster.items()):
        eligible = [
            turn for turn in cluster_turns
            if turn.get("embedding_status") == "eligible"
        ]
        matrix = [
            embeddings_by_turn[turn["embedding_key"]]
            for turn in eligible
        ]

        if matrix:
            normalized = np.stack([l2_normalize(row) for row in matrix])
            weights = np.asarray(
                [min(turn["duration"], 4.0) for turn in eligible],
                dtype=np.float32,
            )
            centroid = l2_normalize(
                np.average(normalized, axis=0, weights=weights)
            )
            prototypes[cluster_key] = centroid
            if len(normalized) >= 2:
                cohesion = normalized @ centroid
                cohesion_median = float(np.median(cohesion))
                cohesion_min = float(np.min(cohesion))
            else:
                cohesion_median = None
                cohesion_min = None
        else:
            cohesion_median = None
            cohesion_min = None

        summaries.append({
            "cluster_key": cluster_key,
            "turn_count": len(cluster_turns),
            "total_rttm_speech_seconds": round(
                sum(turn["duration"] for turn in cluster_turns), 3
            ),
            "eligible_anchor_count": len(eligible),
            "too_short_count": sum(
                turn.get("embedding_status") == "too_short_for_anchor"
                for turn in cluster_turns
            ),
            "overlap_rejected_count": sum(
                turn.get("embedding_status") == "rejected_other_speaker_overlap"
                for turn in cluster_turns
            ),
            "prototype_available": bool(matrix),
            "within_cluster_cosine_median": (
                round(cohesion_median, 4)
                if cohesion_median is not None else None
            ),
            "within_cluster_cosine_min": (
                round(cohesion_min, 4)
                if cohesion_min is not None else None
            ),
        })

    return prototypes, summaries, embeddings_by_turn


def compare_to_reference(
    reference_keys: list[str],
    reference_embeddings: np.ndarray,
    scene2_prototypes: dict[str, np.ndarray],
):
    pair_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []

    for scene2_key, scene2_embedding in sorted(scene2_prototypes.items()):
        scored = [
            (
                reference_keys[index],
                float(np.dot(scene2_embedding, reference_embeddings[index])),
            )
            for index in range(len(reference_keys))
        ]
        scored.sort(key=lambda item: item[1], reverse=True)

        for rank, (reference_key, score) in enumerate(scored, 1):
            pair_rows.append({
                "scene2_cluster": scene2_key,
                "reference_scene1_cluster": reference_key,
                "cosine_similarity": round(score, 5),
                "rank_for_scene2_cluster": rank,
            })

        best = scored[0] if scored else (None, None)
        second = scored[1] if len(scored) > 1 else (None, None)
        candidate_rows.append({
            "scene2_cluster": scene2_key,
            "top_reference_cluster": best[0],
            "top_cosine_similarity": (
                round(best[1], 5) if best[1] is not None else None
            ),
            "second_reference_cluster": second[0],
            "second_cosine_similarity": (
                round(second[1], 5) if second[1] is not None else None
            ),
            "top_minus_second_margin": (
                round(best[1] - second[1], 5)
                if best[1] is not None and second[1] is not None else None
            ),
            "decision": "ranked_candidate_only_manual_confirmation_required",
        })

    return pair_rows, candidate_rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    if args.threads < 1:
        raise ValueError("--threads must be >= 1")
    if args.min_anchor_seconds < 1.0:
        raise ValueError("--min-anchor-seconds must be >= 1.0")

    wav_path = Path(args.wav)
    rttm_path = Path(args.rttm)
    reference_path = Path(args.reference_prototypes_npz)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    info = sf.info(str(wav_path))
    if info.channels != 1:
        raise RuntimeError(
            f"Expected a mono WAV after explicit channel selection, got {info.channels} channels. "
            "Do not average the original multichannel file; extract the selected channel first."
        )
    if info.frames <= 0 or info.samplerate <= 0:
        raise RuntimeError("Input WAV has invalid audio metadata.")

    torch.set_num_threads(args.threads)
    device = torch.device("cpu")

    print("Loading mono scene audio...")
    waveform = read_audio(wav_path)
    audio_duration = waveform.shape[1] / 16000.0
    print(f"Audio duration after resampling: {audio_duration:.3f} sec")

    turns = read_single_scene_rttm(rttm_path, audio_duration)
    mark_other_speaker_overlap(turns)
    scene2_cluster_count = len({turn["cluster_key"] for turn in turns})
    print(f"Scene-2 local speaker clusters: {scene2_cluster_count}")

    print("Loading first-scene ECAPA prototype gallery...")
    reference_keys, reference_embeddings = load_reference_gallery(reference_path)
    print(f"Reference prototypes: {len(reference_keys)}")

    print("Loading ECAPA-TDNN VoxCeleb model...")
    feature_extractor, embedding_model = build_ecapa(
        Path(args.speakerlab_root),
        args.model_cache,
        device,
    )

    prototypes, cluster_summaries, turn_embeddings = extract_scene2_prototypes(
        turns,
        waveform,
        feature_extractor,
        embedding_model,
        device,
        args.min_anchor_seconds,
        args.context_seconds,
        args.max_other_speaker_overlap,
    )

    pair_rows, candidate_rows = compare_to_reference(
        reference_keys,
        reference_embeddings,
        prototypes,
    )

    for turn in turns:
        for key in ("start", "end", "duration", "max_other_speaker_overlap_seconds"):
            if key in turn:
                turn[key] = round(float(turn[key]), 3)

    summary = {
        "experiment": "cross_scene_ecapa_registry_candidate_probe",
        "scene2_source_audio": str(wav_path),
        "scene2_rttm": str(rttm_path),
        "reference_gallery_npz": str(reference_path),
        "embedding_model": MODEL_ID,
        "embedding_model_revision": MODEL_REVISION,
        "embedding_dimension": 192,
        "device": "cpu",
        "scene2_audio_channels_required": 1,
        "scene2_rttm_turn_count": len(turns),
        "scene2_local_cluster_count": scene2_cluster_count,
        "scene2_clusters_with_prototypes": len(prototypes),
        "scene1_reference_prototype_count": len(reference_keys),
        "anchor_min_seconds": args.min_anchor_seconds,
        "context_seconds": args.context_seconds,
        "max_other_speaker_overlap_seconds": args.max_other_speaker_overlap,
        "scene2_cluster_summaries": cluster_summaries,
        "ranked_candidates": candidate_rows,
        "important": (
            "Cosine similarity is a ranking diagnostic, not a calibrated identity probability. "
            "The first-scene gallery contains anonymous cluster prototypes. The manually verified character labels are not loaded by this inference path and remain reserved for post-hoc evaluation. "
            "No speaker identities are merged automatically. A cross-scene link remains provisional "
            "until the candidate voices are independently confirmed by listening or a held-out "
            "same/different-speaker evaluation."
        ),
    }

    prefix = output_dir / "cross_scene_registry_probe"
    summary_path = prefix.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_csv(prefix.with_suffix(".pairwise_similarity.csv"), pair_rows)
    write_csv(prefix.with_suffix(".candidate_matches.csv"), candidate_rows)

    cluster_keys = sorted(prototypes)
    prototype_matrix = (
        np.stack([prototypes[key] for key in cluster_keys])
        if cluster_keys else np.empty((0, 192), dtype=np.float32)
    )
    embedding_keys = sorted(turn_embeddings)
    turn_matrix = (
        np.stack([turn_embeddings[key] for key in embedding_keys])
        if embedding_keys else np.empty((0, 192), dtype=np.float32)
    )
    np.savez_compressed(
        prefix.with_suffix(".embeddings.npz"),
        cluster_keys=np.asarray(cluster_keys, dtype=str),
        prototype_embeddings=prototype_matrix,
        turn_embedding_keys=np.asarray(embedding_keys, dtype=str),
        turn_embeddings=turn_matrix,
        reference_cluster_keys=np.asarray(reference_keys, dtype=str),
        reference_prototype_embeddings=reference_embeddings,
    )
    prefix.with_suffix(".turns.json").write_text(
        json.dumps(turns, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n========== COMPLETE ==========")
    print(f"Scene-2 turns: {len(turns)}")
    print(f"Scene-2 local clusters: {scene2_cluster_count}")
    print(f"Scene-2 cluster prototypes: {len(prototypes)}")
    print(f"Reference prototypes: {len(reference_keys)}")
    print(f"Ranked cluster pairs: {len(pair_rows)}")
    print(f"Summary: {summary_path}")
    print("NOTE: no cross-scene speaker merges were performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
