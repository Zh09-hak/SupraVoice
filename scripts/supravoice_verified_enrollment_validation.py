from __future__ import annotations

"""Verified Enrollment Validation — SupraVoice Speaker Registry.

ECAPA-only evaluation on the manually confirmed cross-scene voice clips
(review_queue.csv, owner listening review committed as ec63149).

What this script does:
  * extracts one ECAPA embedding per verified clip (no diarization rerun);
  * computes every pairwise cosine between the 14 verified identity clips;
  * scores labelled same-character / different-character pairs, split by
    channel (direct vs radio_tv) and by scene relation (within / cross);
  * builds channel-aware enrollment prototypes and runs a leave-one-out
    enrollment check (each clip is excluded from its own prototype);
  * reports a diagnostic EER-like operating point with explicit caveats.

What this script deliberately does NOT do:
  * no NeMo / diarization rerun;
  * no automatic speaker-identity assignment or merging;
  * no production threshold selection (3 identities, 2 scenes is far too
    small for calibration);
  * the two overlap-inspection clips are excluded from enrollment and
    pairs, and are preserved only as an overlap-handling test inventory.

Character labels are used ONLY to group pairs for evaluation after
embedding extraction. The embedding path itself is label-blind.
"""

import argparse
import csv
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from supravoice_scene_speaker_registry_probe import (
    MODEL_ID,
    MODEL_REVISION,
    SAMPLE_RATE,
    build_ecapa,
    extract_one_embedding,
    read_audio,
)

REVIEW_QUEUE_COMMIT = "ec63149"
DEFAULT_CONTEXT_SECONDS = 0.03

# Verified enrollment manifest.
# character / channel / scene / expected human_verdict are taken from the
# owner's filled review_queue.csv (commit ec63149). Times are read from the
# CSV at runtime, not hardcoded here.
# channel: "direct" = normal dialogue mix; "radio_tv" = old TV/radio effect
# noted by the owner for the first-scene Donovan samples.
ENROLLMENT_CLIPS: list[tuple[str, str, str, str, str]] = [
    ("S2_DON_CAND_01", "Donovan", "direct", "scene2", "same"),
    ("S2_DON_CAND_02", "Donovan", "direct", "scene2", "same"),
    ("S2_DON_CAND_03", "Donovan", "direct", "scene2", "same"),
    ("S2_DON_CAND_04", "Donovan", "direct", "scene2", "same"),
    ("S1_DON_01", "Donovan", "radio_tv", "scene1", "same"),
    ("S1_DON_02", "Donovan", "radio_tv", "scene1", "same"),
    ("S1_DON_03", "Donovan", "radio_tv", "scene1", "same"),
    ("S2_LIN_CAND_01", "Lincoln", "direct", "scene2", "same"),
    ("S2_LIN_CAND_02", "Lincoln", "direct", "scene2", "same"),
    ("S2_LIN_CAND_03", "Lincoln", "direct", "scene2", "same"),
    ("S1_LIN_01", "Lincoln", "direct", "scene1", "same"),
    ("S1_LIN_02", "Lincoln", "direct", "scene1", "same"),
    ("S1_SEN_01", "Senator Blake", "direct", "scene1", "different"),
    ("S1_SEN_02", "Senator Blake", "direct", "scene1", "different"),
]

# S2_DON_CAND_03 originally starts at 40.491 s, but scene2/speaker_3
# (radio police) overlaps until 40.879 s. Use only the clean tail, and
# disable context padding so the crop cannot re-enter the overlap.
TRIM_OVERRIDES: dict[str, dict[str, Any]] = {
    "S2_DON_CAND_03": {
        "start": 40.879,
        "end": 47.369,
        "context_seconds": 0.0,
        "reason": (
            "First 0.388 s overlaps scene2/speaker_3 (radio police). "
            "Trimmed to 40.879-47.369 after speaker_3 ends; context padding "
            "disabled so the crop cannot re-enter the overlap region."
        ),
    }
}

OVERLAP_CLIP_IDS = ["S2_OVERLAP_01", "S2_OVERLAP_02"]

CAVEAT = (
    "This evaluation covers only three manually confirmed identities from two "
    "scenes. Clips sharing a scene and a NeMo cluster are correlated, so pair "
    "counts overstate independent evidence. Any EER-like threshold reported "
    "here is a diagnostic on this tiny set, NOT a calibrated production "
    "threshold. No speaker identities are assigned or merged automatically. "
    "Open-set 'unknown' handling requires more confirmed characters and more "
    "confirmed different-speaker pairs before any threshold is selected."
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "ECAPA-only verified enrollment validation on manually confirmed "
            "cross-scene clips. Diagnostic only; no automatic identity assignment."
        )
    )
    parser.add_argument(
        "--scene1-wav",
        default=r"samples\fmv_0200_channel03_full.wav",
        help="Mono channel-3 WAV of the first scene (local, gitignored)",
    )
    parser.add_argument(
        "--scene2-wav",
        default=r"results\cross_scene_validation\fmv_0620_a3_donovan_counterfeiter_0\fmv_0620_channel03.wav",
        help="Mono channel-3 WAV of the second scene",
    )
    parser.add_argument(
        "--review-queue",
        default=r"results\cross_scene_validation\fmv_0620_a3_donovan_counterfeiter_0\review_clips\review_queue.csv",
        help="Owner-filled review queue CSV (source of clip times and verdicts)",
    )
    parser.add_argument(
        "--output-dir",
        default=r"results\verified_enrollment_validation",
    )
    parser.add_argument(
        "--speakerlab-root",
        default=r"C:\SupraVoice_Benchmark\tools\3D-Speaker",
    )
    parser.add_argument("--model-cache", default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--min-clip-seconds", type=float, default=1.50)
    parser.add_argument(
        "--context-seconds",
        type=float,
        default=DEFAULT_CONTEXT_SECONDS,
        help="Default padding around each clip; trimmed clips override this to 0",
    )
    return parser.parse_args()


def parse_seconds(raw: str) -> float:
    """Parse CSV times written with either decimal dot or decimal comma.

    PowerShell Export-Csv under a comma-decimal locale writes '15,031'.
    float('15,031') would fail, so normalize the decimal separator first.
    """
    text = str(raw).strip().strip('"').replace(",", ".")
    value = float(text)
    if not np.isfinite(value):
        raise ValueError(f"Non-finite time value: {raw!r}")
    return value


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise RuntimeError("Cannot normalize an empty or zero-length embedding.")
    return (vector / norm).astype(np.float32)


def load_review_queue(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Review queue not found: {path}")
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "clip_id",
            "scene",
            "source_start_seconds",
            "source_end_seconds",
            "human_verdict",
            "human_notes",
        }
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise RuntimeError(
                f"Review queue is missing columns: {', '.join(sorted(missing))}"
            )
        for row in reader:
            clip_id = (row["clip_id"] or "").strip()
            if not clip_id:
                continue
            rows[clip_id] = {
                "scene": (row["scene"] or "").strip(),
                "start": parse_seconds(row["source_start_seconds"]),
                "end": parse_seconds(row["source_end_seconds"]),
                "verdict": (row["human_verdict"] or "").strip().lower(),
                "notes": (row["human_notes"] or "").strip(),
                "anonymous_cluster": (row.get("anonymous_cluster") or "").strip(),
            }
    if not rows:
        raise RuntimeError("Review queue contains no rows.")
    return rows


def build_enrollment_manifest(
    queue: dict[str, dict[str, Any]],
    default_context: float,
) -> list[dict[str, Any]]:
    manifest: list[dict[str, Any]] = []
    for clip_id, character, channel, scene, expected_verdict in ENROLLMENT_CLIPS:
        if clip_id not in queue:
            raise RuntimeError(
                f"Verified clip {clip_id} is missing from the review queue. "
                "Do not edit clip IDs; re-export and re-review if the queue changed."
            )
        row = queue[clip_id]
        if row["verdict"] != expected_verdict:
            raise RuntimeError(
                f"Verdict mismatch for {clip_id}: expected '{expected_verdict}' "
                f"from the verified review ({REVIEW_QUEUE_COMMIT}), found "
                f"'{row['verdict']}'. Re-check the queue before running."
            )
        if row["scene"] != scene:
            raise RuntimeError(
                f"Scene mismatch for {clip_id}: expected {scene}, found {row['scene']}."
            )

        original_start, original_end = row["start"], row["end"]
        start, end = original_start, original_end
        context = default_context
        trim_reason = ""
        if clip_id in TRIM_OVERRIDES:
            override = TRIM_OVERRIDES[clip_id]
            start = float(override["start"])
            end = float(override["end"])
            context = float(override["context_seconds"])
            trim_reason = str(override["reason"])
        if end <= start:
            raise RuntimeError(f"Invalid interval for {clip_id}: {start}-{end}")

        manifest.append({
            "clip_id": clip_id,
            "character": character,
            "channel": channel,
            "scene": scene,
            "anonymous_cluster": row["anonymous_cluster"],
            "original_start": round(original_start, 3),
            "original_end": round(original_end, 3),
            "start_used": round(start, 3),
            "end_used": round(end, 3),
            "duration_used": round(end - start, 3),
            "context_seconds": context,
            "trim_reason": trim_reason,
            "human_verdict": row["verdict"],
            "human_notes": row["notes"],
        })
    return manifest


def build_overlap_inventory(queue: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    inventory = []
    for clip_id in OVERLAP_CLIP_IDS:
        if clip_id not in queue:
            continue
        row = queue[clip_id]
        inventory.append({
            "clip_id": clip_id,
            "scene": row["scene"],
            "anonymous_cluster": row["anonymous_cluster"],
            "start": round(row["start"], 3),
            "end": round(row["end"], 3),
            "human_verdict": row["verdict"],
            "human_notes": row["notes"],
            "policy": (
                "Excluded from enrollment and identity pairs: mixed radio police "
                "voice plus overlapping Lincoln. Kept as an overlap-handling test "
                "case; never use as a clean voice reference."
            ),
        })
    return inventory


def duration_weighted_prototype(
    clip_ids: list[str],
    embeddings: dict[str, np.ndarray],
    durations: dict[str, float],
) -> np.ndarray:
    matrix = np.stack([embeddings[cid] for cid in clip_ids])
    weights = np.asarray(
        [min(durations[cid], 4.0) for cid in clip_ids], dtype=np.float32
    )
    return l2_normalize(np.average(matrix, axis=0, weights=weights))


def score_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "min": None, "median": None, "mean": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(arr.min()), 4),
        "median": round(float(np.median(arr)), 4),
        "mean": round(float(arr.mean()), 4),
        "max": round(float(arr.max()), 4),
    }


def channel_pair_label(a: str, b: str) -> str:
    return "|".join(sorted([a, b]))


def scene_relation(a: str, b: str) -> str:
    return "cross_scene" if a != b else f"within_{a}"


def diagnostic_eer(positives: list[float], negatives: list[float]) -> dict[str, Any] | None:
    if not positives or not negatives:
        return None
    best: dict[str, Any] | None = None
    for threshold in sorted(set(positives + negatives)):
        far = sum(1 for s in negatives if s >= threshold) / len(negatives)
        frr = sum(1 for s in positives if s < threshold) / len(positives)
        diff = abs(far - frr)
        if best is None or diff < best["_abs_diff"]:
            best = {
                "threshold": round(float(threshold), 4),
                "far": round(far, 4),
                "frr": round(frr, 4),
                "eer_approx": round((far + frr) / 2.0, 4),
                "_abs_diff": diff,
            }
    if best is not None:
        best.pop("_abs_diff", None)
        best["status"] = "diagnostic_only_not_a_production_threshold"
    return best


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    if args.threads < 1:
        raise ValueError("--threads must be >= 1")
    if args.min_clip_seconds < 0.5:
        raise ValueError("--min-clip-seconds must be >= 0.5")

    scene1_path = Path(args.scene1_wav)
    scene2_path = Path(args.scene2_wav)
    queue_path = Path(args.review_queue)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for wav_path in (scene1_path, scene2_path):
        if not wav_path.is_file():
            raise FileNotFoundError(
                f"Required WAV not found: {wav_path}. The first-scene samples are "
                "gitignored and must exist locally."
            )
        info = sf.info(str(wav_path))
        if info.channels != 1:
            raise RuntimeError(
                f"Expected a mono channel-extract WAV, got {info.channels} channels "
                f"for {wav_path}. Do not average the original multichannel file."
            )

    print("Loading review queue and building verified enrollment manifest...")
    queue = load_review_queue(queue_path)
    manifest = build_enrollment_manifest(queue, args.context_seconds)
    overlap_inventory = build_overlap_inventory(queue)
    print(f"Verified enrollment clips: {len(manifest)}")
    print(f"Overlap inventory clips (excluded): {len(overlap_inventory)}")

    torch.set_num_threads(args.threads)
    device = torch.device("cpu")

    print("Loading scene audio (resampled to 16 kHz)...")
    waveforms = {
        "scene1": read_audio(scene1_path),
        "scene2": read_audio(scene2_path),
    }
    durations_sec = {
        name: waveform.shape[1] / SAMPLE_RATE
        for name, waveform in waveforms.items()
    }
    for name, dur in durations_sec.items():
        print(f"  {name}: {dur:.3f} s")

    for item in manifest:
        if item["duration_used"] < args.min_clip_seconds:
            raise RuntimeError(
                f"Clip {item['clip_id']} is shorter than --min-clip-seconds "
                f"({item['duration_used']} < {args.min_clip_seconds})."
            )
        limit = durations_sec[item["scene"]]
        if item["end_used"] + item["context_seconds"] > limit + 1e-6:
            raise RuntimeError(
                f"Clip {item['clip_id']} exceeds audio duration of {item['scene']}."
            )

    print("Loading ECAPA-TDNN VoxCeleb model...")
    feature_extractor, embedding_model = build_ecapa(
        Path(args.speakerlab_root), args.model_cache, device
    )

    embeddings: dict[str, np.ndarray] = {}
    durations: dict[str, float] = {}
    print(f"Extracting {len(manifest)} clip embeddings (CPU)...")
    for index, item in enumerate(manifest, 1):
        turn = {
            "start": item["start_used"],
            "end": item["end_used"],
            "cluster_key": f"{item['character']}/{item['clip_id']}",
        }
        embeddings[item["clip_id"]] = extract_one_embedding(
            turn,
            waveforms[item["scene"]],
            feature_extractor,
            embedding_model,
            device,
            item["context_seconds"],
        )
        durations[item["clip_id"]] = item["duration_used"]
        print(f"  {index}/{len(manifest)} {item['clip_id']} ({item['character']}, {item['channel']})")

    # ---- full pairwise matrix -------------------------------------------
    pair_rows: list[dict[str, Any]] = []
    positives: list[float] = []
    negatives: list[float] = []
    positive_by_channel: dict[str, list[float]] = defaultdict(list)
    negative_by_channel: dict[str, list[float]] = defaultdict(list)
    positive_by_scene: dict[str, list[float]] = defaultdict(list)
    negative_by_scene: dict[str, list[float]] = defaultdict(list)

    for a, b in combinations(manifest, 2):
        score = float(np.dot(embeddings[a["clip_id"]], embeddings[b["clip_id"]]))
        same = a["character"] == b["character"]
        ch_pair = channel_pair_label(a["channel"], b["channel"])
        sc_rel = scene_relation(a["scene"], b["scene"])
        pair_rows.append({
            "clip_a": a["clip_id"],
            "clip_b": b["clip_id"],
            "character_a": a["character"],
            "character_b": b["character"],
            "channel_a": a["channel"],
            "channel_b": b["channel"],
            "scene_a": a["scene"],
            "scene_b": b["scene"],
            "channel_pair": ch_pair,
            "scene_relation": sc_rel,
            "pair_label": "same" if same else "different",
            "cosine_similarity": round(score, 5),
        })
        if same:
            positives.append(score)
            positive_by_channel[ch_pair].append(score)
            positive_by_scene[sc_rel].append(score)
        else:
            negatives.append(score)
            negative_by_channel[ch_pair].append(score)
            negative_by_scene[sc_rel].append(score)

    # ---- channel-aware enrollment galleries ------------------------------
    galleries: dict[tuple[str, str], list[str]] = defaultdict(list)
    for item in manifest:
        galleries[(item["character"], item["channel"])].append(item["clip_id"])
    gallery_prototypes = {
        key: duration_weighted_prototype(ids, embeddings, durations)
        for key, ids in sorted(galleries.items())
    }
    gallery_keys = [f"{ch}|{chn}" for (ch, chn) in gallery_prototypes]
    prototype_matrix_rows = []
    for (ch_a, chn_a), proto_a in gallery_prototypes.items():
        for (ch_b, chn_b), proto_b in gallery_prototypes.items():
            prototype_matrix_rows.append({
                "gallery_a": f"{ch_a}|{chn_a}",
                "gallery_b": f"{ch_b}|{chn_b}",
                "cosine_similarity": round(float(np.dot(proto_a, proto_b)), 5),
            })

    # ---- leave-one-out enrollment scoring --------------------------------
    by_id = {item["clip_id"]: item for item in manifest}
    loo_rows: list[dict[str, Any]] = []
    margins: list[float] = []
    top1_correct = 0
    top1_total = 0
    for item in manifest:
        cid = item["clip_id"]
        character = item["character"]
        channel = item["channel"]
        own_key = (character, channel)
        others = [other for other in galleries[own_key] if other != cid]
        own_loo_proto = (
            duration_weighted_prototype(others, embeddings, durations)
            if others else None
        )
        own_loo_cosine = (
            float(np.dot(embeddings[cid], own_loo_proto))
            if own_loo_proto is not None else None
        )

        cross_channel_cosine = None
        cross_channel_key = None
        for (ch, chn), proto in gallery_prototypes.items():
            if ch == character and chn != channel:
                cross_channel_key = f"{ch}|{chn}"
                cross_channel_cosine = float(np.dot(embeddings[cid], proto))

        other_character_cosines = {
            f"{ch}|{chn}": float(np.dot(embeddings[cid], proto))
            for (ch, chn), proto in gallery_prototypes.items()
            if ch != character
        }
        best_other = (
            max(other_character_cosines.values())
            if other_character_cosines else None
        )
        margin = (
            own_loo_cosine - best_other
            if own_loo_cosine is not None and best_other is not None else None
        )
        if margin is not None:
            margins.append(margin)

        candidates: dict[str, float] = {}
        if own_loo_cosine is not None:
            candidates[f"{character}|{channel}(LOO)"] = own_loo_cosine
        if cross_channel_key is not None and cross_channel_cosine is not None:
            candidates[cross_channel_key] = cross_channel_cosine
        candidates.update(other_character_cosines)
        top_gallery = max(candidates, key=candidates.get) if candidates else None
        correct = bool(top_gallery and top_gallery.startswith(f"{character}|"))
        if top_gallery is not None:
            top1_total += 1
            top1_correct += int(correct)

        loo_rows.append({
            "clip_id": cid,
            "character": character,
            "channel": channel,
            "scene": item["scene"],
            "own_gallery": f"{character}|{channel}",
            "own_gallery_anchors_excluding_self": len(others),
            "own_loo_prototype_cosine": (
                round(own_loo_cosine, 5) if own_loo_cosine is not None else None
            ),
            "cross_channel_own_gallery": cross_channel_key,
            "cross_channel_own_cosine": (
                round(cross_channel_cosine, 5)
                if cross_channel_cosine is not None else None
            ),
            "best_other_character_cosine": (
                round(best_other, 5) if best_other is not None else None
            ),
            "own_minus_best_other_margin": (
                round(margin, 5) if margin is not None else None
            ),
            "top1_gallery": top_gallery,
            "top1_character_correct": correct,
            "weak_gallery_note": (
                "only one remaining anchor after leave-one-out"
                if len(others) == 1 else ""
            ),
        })

    eer = diagnostic_eer(positives, negatives)
    separation_gap = (
        round(min(positives) - max(negatives), 5)
        if positives and negatives else None
    )

    # ---- persist ----------------------------------------------------------
    prefix = output_dir / "verified_enrollment_validation"
    write_csv(prefix.with_suffix(".enrollment_manifest.csv"), manifest)
    write_csv(prefix.with_suffix(".pairwise_all.csv"), pair_rows)
    write_csv(prefix.with_suffix(".loo_prototype_scores.csv"), loo_rows)
    write_csv(prefix.with_suffix(".gallery_prototype_similarity.csv"), prototype_matrix_rows)

    clip_ids = [item["clip_id"] for item in manifest]
    np.savez_compressed(
        prefix.with_suffix(".embeddings.npz"),
        clip_ids=np.asarray(clip_ids, dtype=str),
        clip_embeddings=np.stack([embeddings[cid] for cid in clip_ids]),
        gallery_keys=np.asarray(gallery_keys, dtype=str),
        gallery_prototypes=np.stack(
            [gallery_prototypes[key] for key in sorted(gallery_prototypes)]
        ),
    )

    summary = {
        "experiment": "verified_enrollment_validation",
        "review_queue_source_commit": REVIEW_QUEUE_COMMIT,
        "scene1_wav": str(scene1_path),
        "scene2_wav": str(scene2_path),
        "review_queue": str(queue_path),
        "embedding_model": MODEL_ID,
        "embedding_model_revision": MODEL_REVISION,
        "embedding_dimension": 192,
        "device": "cpu",
        "min_clip_seconds": args.min_clip_seconds,
        "default_context_seconds": args.context_seconds,
        "enrollment_clip_count": len(manifest),
        "characters": sorted({item["character"] for item in manifest}),
        "galleries": {
            f"{ch}|{chn}": len(ids) for (ch, chn), ids in sorted(galleries.items())
        },
        "pair_counts": {
            "total": len(pair_rows),
            "same_character": len(positives),
            "different_character": len(negatives),
        },
        "same_character_stats": score_stats(positives),
        "different_character_stats": score_stats(negatives),
        "same_character_by_channel_pair": {
            key: score_stats(values)
            for key, values in sorted(positive_by_channel.items())
        },
        "different_character_by_channel_pair": {
            key: score_stats(values)
            for key, values in sorted(negative_by_channel.items())
        },
        "same_character_by_scene_relation": {
            key: score_stats(values)
            for key, values in sorted(positive_by_scene.items())
        },
        "different_character_by_scene_relation": {
            key: score_stats(values)
            for key, values in sorted(negative_by_scene.items())
        },
        "separation_gap_min_positive_minus_max_negative": separation_gap,
        "diagnostic_eer_like_point": eer,
        "leave_one_out_enrollment": {
            "top1_character_accuracy": (
                round(top1_correct / top1_total, 4) if top1_total else None
            ),
            "top1_correct": top1_correct,
            "top1_total": top1_total,
            "own_minus_best_other_margin_stats": score_stats(margins),
            "clips_with_nonpositive_margin": sum(1 for m in margins if m <= 0),
        },
        "overlap_inventory_excluded_from_pairs": overlap_inventory,
        "automatic_identity_assignment": False,
        "important": CAVEAT,
    }
    summary_path = prefix.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---- markdown report --------------------------------------------------
    def stats_line(stats: dict[str, Any]) -> str:
        if not stats["count"]:
            return "| — | 0 | — | — | — | — |"
        return (
            f"| {stats['count']} | {stats['min']:.4f} | {stats['median']:.4f} "
            f"| {stats['mean']:.4f} | {stats['max']:.4f} |"
        )

    report_lines = [
        "# Verified Enrollment Validation — SupraVoice Speaker Registry",
        "",
        f"Source of truth: owner-filled `review_queue.csv` (commit `{REVIEW_QUEUE_COMMIT}`).",
        f"Embedding model: `{MODEL_ID}` revision `{MODEL_REVISION}` (192-dim, CPU).",
        "",
        "## Enrollment set",
        "",
        "| Clip | Character | Channel | Scene | Used interval (s) | Verdict |",
        "|---|---|---|---|---|---|",
    ]
    for item in manifest:
        report_lines.append(
            f"| {item['clip_id']} | {item['character']} | {item['channel']} "
            f"| {item['scene']} | {item['start_used']:.3f}–{item['end_used']:.3f} "
            f"| {item['human_verdict']} |"
        )
    report_lines += [
        "",
        f"Pairs: **{len(pair_rows)}** total = **{len(positives)}** same-character "
        f"+ **{len(negatives)}** different-character.",
        "",
        "## Same-character (positive) cosine statistics",
        "",
        "| Scope | N | Min | Median | Mean | Max |",
        "|---|---|---|---|---|---|",
        f"| all positives {stats_line(score_stats(positives))}",
    ]
    for key, values in sorted(positive_by_channel.items()):
        report_lines.append(f"| channel: {key} {stats_line(score_stats(values))}")
    for key, values in sorted(positive_by_scene.items()):
        report_lines.append(f"| scene: {key} {stats_line(score_stats(values))}")
    report_lines += [
        "",
        "## Different-character (negative) cosine statistics",
        "",
        "| Scope | N | Min | Median | Mean | Max |",
        "|---|---|---|---|---|---|",
        f"| all negatives {stats_line(score_stats(negatives))}",
    ]
    for key, values in sorted(negative_by_channel.items()):
        report_lines.append(f"| channel: {key} {stats_line(score_stats(values))}")
    report_lines += [
        "",
        f"Separation gap (min positive − max negative): **{separation_gap}**",
        "",
        "## Diagnostic EER-like operating point",
        "",
    ]
    if eer:
        report_lines.append(
            f"threshold={eer['threshold']}, FAR={eer['far']}, FRR={eer['frr']}, "
            f"EER≈{eer['eer_approx']} — **diagnostic only, not a production threshold**."
        )
    else:
        report_lines.append("Not computable (empty positive or negative set).")
    report_lines += [
        "",
        "## Channel-aware enrollment galleries",
        "",
        "| Gallery | Clips |",
        "|---|---|",
    ]
    for (ch, chn), ids in sorted(galleries.items()):
        report_lines.append(f"| {ch}\|{chn} | {len(ids)} |")
    report_lines += [
        "",
        "Prototype×prototype cosines are in "
        "`verified_enrollment_validation.gallery_prototype_similarity.csv`.",
        "",
        "## Leave-one-out enrollment check",
        "",
        f"Top-1 character accuracy: **{top1_correct}/{top1_total}**. "
        f"Clips with non-positive own-vs-best-other margin: "
        f"**{sum(1 for m in margins if m <= 0)}**.",
        "",
        "Per-clip details: `verified_enrollment_validation.loo_prototype_scores.csv`.",
        "",
        "## Overlap inventory (excluded from enrollment and pairs)",
        "",
    ]
    for row in overlap_inventory:
        report_lines.append(
            f"- `{row['clip_id']}` ({row['anonymous_cluster']}, "
            f"{row['start']:.3f}–{row['end']:.3f} s): verdict `{row['human_verdict']}`. "
            f"{row['human_notes']}"
        )
    report_lines += [
        "",
        "## Caveats",
        "",
        CAVEAT,
        "",
        "## Next steps",
        "",
        "1. Confirm more characters (Giorgi, Marcano, Ellis, Father James, Sammy, Danny) "
        "with the same targeted A/B listening workflow to grow the negative-pair pool.",
        "2. Only then calibrate an open-set acceptance threshold on a held-out set "
        "and report false-merge / false-split / abstention rates separately.",
        "3. Keep the radio/TV channel as a separate enrollment domain; do not blend "
        "radio-effect embeddings into the direct-dialogue prototype.",
        "4. Keep the overlap case as a dedicated overlap-handling test.",
        "",
    ]
    report_path = prefix.with_suffix(".report.md")
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print("\n========== COMPLETE ==========")
    print(f"Enrollment clips: {len(manifest)}")
    print(f"Labeled pairs: {len(pair_rows)} ({len(positives)} same / {len(negatives)} different)")
    print(f"Same-character stats: {score_stats(positives)}")
    print(f"Different-character stats: {score_stats(negatives)}")
    print(f"Separation gap: {separation_gap}")
    if eer:
        print(f"Diagnostic EER-like point: {eer}")
    print(f"LOO top-1 character accuracy: {top1_correct}/{top1_total}")
    print(f"Summary: {summary_path}")
    print(f"Report: {report_path}")
    print("NOTE: no automatic speaker-identity assignment was performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
