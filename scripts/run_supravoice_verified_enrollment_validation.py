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

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from supravoice_scene_speaker_registry_probe import (  # noqa: E402
    MODEL_ID,
    MODEL_REVISION,
    build_ecapa,
    extract_one_embedding,
    read_audio,
)

DEFAULT_SCENE1_WAV = REPO_ROOT / "samples" / "fmv_0200_channel03_full.wav"
DEFAULT_SCENE2_WAV = (
    REPO_ROOT / "results" / "cross_scene_validation"
    / "fmv_0620_a3_donovan_counterfeiter_0" / "fmv_0620_channel03.wav"
)
DEFAULT_ANCHORS_CSV = (
    REPO_ROOT / "reference" / "verified_cross_scene_enrollment_anchors.csv"
)
DEFAULT_OUTPUT_DIR = (
    REPO_ROOT / "results" / "cross_scene_validation"
    / "fmv_0620_a3_donovan_counterfeiter_0" / "verified_enrollment_validation"
)
DEFAULT_SPEAKERLAB_ROOT = Path(r"C:\SupraVoice_Benchmark\tools\3D-Speaker")
EMBEDDING_DIMENSION = 192
REQUIRED_COLUMNS = {
    "anchor_id", "character_id", "scene_id", "source_key",
    "start_seconds", "end_seconds", "acoustic_condition",
    "identity_verified", "verification_source", "notes",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate manually verified speaker anchors with ECAPA. Creates "
            "all-pairs cosine scores and ranks scene-2 crops against scene-1 "
            "character centroids. Does not run diarization or merge identities."
        )
    )
    parser.add_argument("--scene1-wav", type=Path, default=DEFAULT_SCENE1_WAV)
    parser.add_argument("--scene2-wav", type=Path, default=DEFAULT_SCENE2_WAV)
    parser.add_argument("--anchors-csv", type=Path, default=DEFAULT_ANCHORS_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--speakerlab-root", type=Path, default=DEFAULT_SPEAKERLAB_ROOT)
    parser.add_argument("--model-cache", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--min-anchor-seconds", type=float, default=1.50)
    parser.add_argument("--context-seconds", type=float, default=0.0)
    parser.add_argument(
        "--validate-only", action="store_true",
        help="Check CSV schema, mono WAV metadata and crop bounds; do not load ECAPA.",
    )
    return parser.parse_args()


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise RuntimeError("Cannot normalize an empty or zero-length embedding.")
    return (vector / norm).astype(np.float32)


def load_anchor_manifest(
    csv_path: Path,
    source_paths: dict[str, Path],
    min_anchor_seconds: float,
) -> list[dict[str, Any]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Anchor manifest not found: {csv_path}")

    anchors: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS.difference(set(reader.fieldnames or []))
        if missing:
            raise ValueError("Missing anchor columns: " + ", ".join(sorted(missing)))

        for line_number, row in enumerate(reader, start=2):
            anchor_id = (row.get("anchor_id") or "").strip()
            if not anchor_id:
                raise ValueError(f"Blank anchor_id at CSV line {line_number}.")
            if anchor_id in seen_ids:
                raise ValueError(f"Duplicate anchor_id: {anchor_id}")
            seen_ids.add(anchor_id)

            if (row.get("identity_verified") or "").strip().lower() not in {
                "yes", "true", "1"
            }:
                raise ValueError(f"{anchor_id} is not marked identity_verified=yes.")

            character_id = (row.get("character_id") or "").strip()
            scene_id = (row.get("scene_id") or "").strip()
            source_key = (row.get("source_key") or "").strip()
            condition = (row.get("acoustic_condition") or "").strip()
            verification_source = (row.get("verification_source") or "").strip()
            if not all([character_id, scene_id, source_key, condition, verification_source]):
                raise ValueError(f"{anchor_id} has a blank metadata field.")
            if source_key not in source_paths:
                raise ValueError(f"{anchor_id} has unsupported source_key: {source_key}")

            try:
                start = float((row.get("start_seconds") or "").strip())
                end = float((row.get("end_seconds") or "").strip())
            except ValueError as exc:
                raise ValueError(
                    f"{anchor_id} has invalid timestamps; use decimal points "
                    "such as 40.879."
                ) from exc

            duration = end - start
            if (
                not np.isfinite(start + end)
                or start < 0
                or duration < min_anchor_seconds
            ):
                raise ValueError(
                    f"{anchor_id} has invalid or too-short bounds "
                    f"{start:.3f}-{end:.3f}s ({duration:.3f}s)."
                )

            anchors.append({
                "anchor_id": anchor_id,
                "character_id": character_id,
                "scene_id": scene_id,
                "source_key": source_key,
                "source_wav": source_paths[source_key],
                "start": start,
                "end": end,
                "duration": duration,
                "acoustic_condition": condition,
                "verification_source": verification_source,
                "notes": (row.get("notes") or "").strip(),
            })

    if not anchors:
        raise RuntimeError("Anchor manifest contains no verified anchors.")
    return anchors


def validate_sources_and_bounds(
    anchors: list[dict[str, Any]],
    source_paths: dict[str, Path],
) -> dict[str, float]:
    durations: dict[str, float] = {}
    for source_key, wav_path in source_paths.items():
        if not wav_path.is_file():
            raise FileNotFoundError(f"{source_key} WAV not found: {wav_path}")
        info = sf.info(str(wav_path))
        if info.channels != 1:
            raise RuntimeError(
                f"{source_key} must be mono; found {info.channels} channels. "
                "Select the intended channel before running this experiment."
            )
        if info.frames <= 0 or info.samplerate <= 0:
            raise RuntimeError(f"{source_key} has invalid WAV metadata.")
        durations[source_key] = info.frames / float(info.samplerate)
        print(
            f"{source_key}: {durations[source_key]:.3f}s, "
            f"{info.samplerate} Hz, mono"
        )

    for anchor in anchors:
        if anchor["end"] > durations[anchor["source_key"]]:
            raise ValueError(
                f"{anchor['anchor_id']} ends at {anchor['end']:.3f}s, "
                f"beyond source duration {durations[anchor['source_key']]:.3f}s."
            )
    return durations


def relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def score_stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0, "mean": None, "std": None, "min": None,
            "median": None, "max": None,
        }
    data = np.asarray(values, dtype=np.float64)
    return {
        "count": int(data.size),
        "mean": round(float(np.mean(data)), 6),
        "std": round(float(np.std(data)), 6),
        "min": round(float(np.min(data)), 6),
        "median": round(float(np.median(data)), 6),
        "max": round(float(np.max(data)), 6),
    }


def build_pairwise_rows(
    anchors: list[dict[str, Any]],
    embeddings: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, left in enumerate(anchors):
        for right in anchors[index + 1:]:
            same_speaker = left["character_id"] == right["character_id"]
            same_scene = left["scene_id"] == right["scene_id"]
            if same_speaker and same_scene:
                group = "same_speaker_same_scene"
            elif same_speaker:
                group = "same_speaker_cross_scene"
            elif same_scene:
                group = "different_speaker_same_scene"
            else:
                group = "different_speaker_cross_scene"

            character_pair = " | ".join(
                sorted([left["character_id"], right["character_id"]])
            )
            score = float(np.dot(
                embeddings[left["anchor_id"]], embeddings[right["anchor_id"]]
            ))
            rows.append({
                "anchor_a": left["anchor_id"],
                "character_a": left["character_id"],
                "scene_a": left["scene_id"],
                "condition_a": left["acoustic_condition"],
                "anchor_b": right["anchor_id"],
                "character_b": right["character_id"],
                "scene_b": right["scene_id"],
                "condition_b": right["acoustic_condition"],
                "character_pair": character_pair,
                "comparison_group": group,
                "same_speaker": str(same_speaker).lower(),
                "same_scene": str(same_scene).lower(),
                "cosine_similarity": round(score, 6),
            })
    return rows


def rank_scene2_against_scene1(
    anchors: list[dict[str, Any]],
    embeddings: dict[str, np.ndarray],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    gallery_members: dict[str, list[np.ndarray]] = defaultdict(list)
    for anchor in anchors:
        if anchor["scene_id"] == "scene1":
            gallery_members[anchor["character_id"]].append(
                embeddings[anchor["anchor_id"]]
            )

    gallery = {
        character: l2_normalize(np.mean(np.stack(vectors), axis=0))
        for character, vectors in gallery_members.items()
    }
    queries = [a for a in anchors if a["scene_id"] == "scene2"]
    if not gallery:
        raise RuntimeError("No scene-1 gallery anchors found.")

    missing = sorted(
        {a["character_id"] for a in queries}.difference(gallery)
    )
    if missing:
        raise RuntimeError(
            "Scene-1 gallery lacks reference anchors for: " + ", ".join(missing)
        )

    rows: list[dict[str, Any]] = []
    correct_ranks: list[int] = []
    top1_correct = 0

    for query in queries:
        scores = [
            (character, float(np.dot(embeddings[query["anchor_id"]], centroid)))
            for character, centroid in gallery.items()
        ]
        scores.sort(key=lambda item: item[1], reverse=True)
        correct_rank = next(
            rank for rank, (character, _) in enumerate(scores, start=1)
            if character == query["character_id"]
        )
        correct_score = next(
            score for character, score in scores
            if character == query["character_id"]
        )
        is_top1 = scores[0][0] == query["character_id"]
        correct_ranks.append(correct_rank)
        top1_correct += int(is_top1)

        for rank, (gallery_character, score) in enumerate(scores, start=1):
            rows.append({
                "query_anchor_id": query["anchor_id"],
                "query_character_ground_truth": query["character_id"],
                "query_scene": query["scene_id"],
                "gallery_character": gallery_character,
                "cosine_similarity": round(score, 6),
                "rank": rank,
                "is_correct_identity": str(
                    gallery_character == query["character_id"]
                ).lower(),
                "correct_identity_rank_for_query": correct_rank,
                "correct_identity_similarity_for_query": round(correct_score, 6),
                "top1_correct_for_query": str(is_top1).lower(),
            })

    summary = {
        "gallery_scene": "scene1",
        "query_scene": "scene2",
        "gallery_anchor_count_by_character": {
            character: len(vectors)
            for character, vectors in sorted(gallery_members.items())
        },
        "query_anchor_count": len(queries),
        "top1_correct_count": top1_correct,
        "top1_accuracy": round(top1_correct / len(queries), 6) if queries else None,
        "mean_correct_identity_rank": (
            round(float(np.mean(correct_ranks)), 6) if correct_ranks else None
        ),
        "correct_identity_rank_counts": {
            str(rank): correct_ranks.count(rank)
            for rank in sorted(set(correct_ranks))
        },
        "interpretation": (
            "Small closed-set scene-1-to-scene-2 ranking over only the "
            "manually verified identities in this manifest. This does not "
            "test rejection of unknown speakers."
        ),
    }
    return rows, summary


def main() -> int:
    args = parse_args()
    if args.threads < 1:
        raise ValueError("--threads must be >= 1.")
    if args.min_anchor_seconds < 1.0:
        raise ValueError("--min-anchor-seconds must be >= 1.0.")
    if args.context_seconds < 0:
        raise ValueError("--context-seconds cannot be negative.")

    source_paths = {"scene1": args.scene1_wav, "scene2": args.scene2_wav}
    anchors = load_anchor_manifest(
        args.anchors_csv, source_paths, args.min_anchor_seconds
    )
    durations = validate_sources_and_bounds(anchors, source_paths)

    character_counts: dict[str, int] = defaultdict(int)
    for anchor in anchors:
        character_counts[anchor["character_id"]] += 1
    print(f"Verified anchors: {len(anchors)}")
    for character, count in sorted(character_counts.items()):
        print(f"  {character}: {count}")

    if args.validate_only:
        print("VALIDATION ONLY: manifest, mono sources and crop bounds are valid.")
        return 0
    if not args.speakerlab_root.is_dir():
        raise FileNotFoundError(
            f"3D-Speaker repository not found: {args.speakerlab_root}"
        )

    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    print("Loading source audio...")
    waveforms = {
        key: read_audio(path) for key, path in source_paths.items()
    }

    print("Loading ECAPA-TDNN VoxCeleb model...")
    feature_extractor, embedding_model = build_ecapa(
        args.speakerlab_root,
        str(args.model_cache) if args.model_cache else None,
        device,
    )

    embeddings: dict[str, np.ndarray] = {}
    anchor_rows: list[dict[str, Any]] = []
    print(f"Extracting {len(anchors)} independent crop embeddings...")
    for index, anchor in enumerate(anchors, start=1):
        crop = {
            "start": anchor["start"],
            "end": anchor["end"],
            "cluster_key": f"{anchor['character_id']}/{anchor['anchor_id']}",
        }
        vector = extract_one_embedding(
            crop,
            waveforms[anchor["source_key"]],
            feature_extractor,
            embedding_model,
            device,
            args.context_seconds,
        )
        if vector.shape != (EMBEDDING_DIMENSION,):
            raise RuntimeError(
                f"{anchor['anchor_id']} produced {vector.shape}, expected "
                f"({EMBEDDING_DIMENSION},)."
            )
        embeddings[anchor["anchor_id"]] = l2_normalize(vector)
        anchor_rows.append({
            "anchor_id": anchor["anchor_id"],
            "character_id": anchor["character_id"],
            "scene_id": anchor["scene_id"],
            "source_key": anchor["source_key"],
            "source_wav": relative_path(anchor["source_wav"]),
            "start_seconds": round(anchor["start"], 3),
            "end_seconds": round(anchor["end"], 3),
            "duration_seconds": round(anchor["duration"], 3),
            "acoustic_condition": anchor["acoustic_condition"],
            "verification_source": anchor["verification_source"],
            "embedding_dimension": EMBEDDING_DIMENSION,
        })
        print(f"  {index}/{len(anchors)}: {anchor['anchor_id']}")

    pairwise_rows = build_pairwise_rows(anchors, embeddings)
    ranking_rows, ranking_summary = rank_scene2_against_scene1(
        anchors, embeddings
    )

    pair_groups: dict[str, list[float]] = defaultdict(list)
    character_pair_scores: dict[str, list[float]] = defaultdict(list)
    for row in pairwise_rows:
        pair_groups[row["comparison_group"]].append(
            float(row["cosine_similarity"])
        )
        character_pair_scores[row["character_pair"]].append(
            float(row["cosine_similarity"])
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.output_dir / "verified_enrollment_anchors_embedded.csv",
        anchor_rows,
    )
    write_csv(
        args.output_dir / "verified_enrollment_pairwise.csv",
        pairwise_rows,
    )
    write_csv(
        args.output_dir / "verified_enrollment_cross_scene_ranking.csv",
        ranking_rows,
    )

    anchor_ids = [a["anchor_id"] for a in anchors]
    np.savez_compressed(
        args.output_dir / "verified_enrollment_anchor_embeddings.npz",
        anchor_ids=np.asarray(anchor_ids, dtype=str),
        character_ids=np.asarray([a["character_id"] for a in anchors], dtype=str),
        scene_ids=np.asarray([a["scene_id"] for a in anchors], dtype=str),
        embeddings=np.stack([embeddings[key] for key in anchor_ids]),
        model_id=np.asarray([MODEL_ID]),
        model_revision=np.asarray([MODEL_REVISION]),
    )

    summary = {
        "experiment": "verified_cross_scene_enrollment_validation",
        "model": {
            "id": MODEL_ID,
            "revision": MODEL_REVISION,
            "embedding_dimension": EMBEDDING_DIMENSION,
            "device": "cpu",
        },
        "inputs": {
            "scene1_wav": relative_path(args.scene1_wav),
            "scene2_wav": relative_path(args.scene2_wav),
            "anchor_manifest": relative_path(args.anchors_csv),
            "source_durations_seconds": {
                key: round(value, 3) for key, value in durations.items()
            },
        },
        "configuration": {
            "threads": args.threads,
            "minimum_anchor_seconds": args.min_anchor_seconds,
            "context_seconds": args.context_seconds,
            "normalization": "L2 per embedding; cosine is the dot product",
        },
        "anchor_count": len(anchors),
        "anchor_count_by_character": dict(sorted(character_counts.items())),
        "pairwise_comparison_count": len(pairwise_rows),
        "pairwise_groups": {
            group: score_stats(values)
            for group, values in sorted(pair_groups.items())
        },
        "character_pair_distributions": {
            pair: score_stats(values)
            for pair, values in sorted(character_pair_scores.items())
        },
        "scene1_gallery_to_scene2_query_ranking": ranking_summary,
        "limitations": [
            "Small owner-reviewed evaluation set; not a representative benchmark.",
            "Some anchors share a scene or recording condition and are correlated.",
            "Scene-1-to-scene-2 ranking is closed-set over only this manifest's identities.",
            "No open-set unknown-speaker rejection threshold is calibrated.",
            "Cosine similarity is a score, not an identity probability.",
            "No fine-tuning, NeMo run, source separation or automatic identity merge.",
            "Character labels in the manifest are evaluation metadata, not inference inputs.",
        ],
        "outputs": [
            "verified_enrollment_anchors_embedded.csv",
            "verified_enrollment_pairwise.csv",
            "verified_enrollment_cross_scene_ranking.csv",
            "verified_enrollment_summary.json",
            "verified_enrollment_anchor_embeddings.npz (local; Git-ignored)",
        ],
    }
    summary_path = args.output_dir / "verified_enrollment_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n========== COMPLETE ==========")
    print(f"Pairwise comparisons: {len(pairwise_rows)}")
    print(
        "Scene-1 gallery top-1: "
        f"{ranking_summary['top1_correct_count']}/"
        f"{ranking_summary['query_anchor_count']}"
    )
    for group, values in sorted(pair_groups.items()):
        stats = score_stats(values)
        print(
            f"{group}: n={stats['count']}, median={stats['median']}, "
            f"min={stats['min']}, max={stats['max']}"
        )
    print(f"Summary: {summary_path}")
    print("No threshold was calibrated and no identities were merged.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
