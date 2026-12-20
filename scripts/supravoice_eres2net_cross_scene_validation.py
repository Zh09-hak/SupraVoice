from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from supravoice.audio import TARGET_SAMPLE_RATE, load_mono_audio
from supravoice.adapters.factory import create_embedding_adapter
from supravoice.speakers import load_speaker_catalog, resolve_speaker_label

SCENE1_AUDIO = ROOT / "samples" / "fmv_0200_channel03_full.wav"
SCENE2_AUDIO = ROOT / "results" / "cross_scene_validation" / "fmv_0620_a3_donovan_counterfeiter_0" / "fmv_0620_channel03.wav"
SCENE3_AUDIO = ROOT / "samples" / "fmv_0391_channel03.wav"
SCENE1_CSV = ROOT / "reference" / "fmv_0200_channel03_reference_candidates.csv"
SCENE2_CSV = ROOT / "reference" / "verified_cross_scene_enrollment_anchors.csv"
SCENE3_CSV = ROOT / "results" / "scene3" / "scene3_reference.csv"
CATALOG = ROOT / "reference" / "speaker_catalog.json"
MODEL = ROOT / "models" / "sherpa" / "3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx"
OUTPUT = ROOT / "results" / "eres2net_cross_scene_validation"


@dataclass(frozen=True)
class Anchor:
    anchor_id: str
    scene: str
    speaker_id: str
    speaker_name: str
    source_key: str
    start: float
    end: float
    condition: str
    annotation_source: str
    annotation_id: str

    @property
    def duration(self) -> float:
        return self.end - self.start


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Annotation file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def number(value: Any, field: str, row_id: str) -> float:
    raw = str(value if value is not None else "").strip()
    if not raw:
        raise ValueError(f"{row_id}: missing {field}")
    if "," in raw and "." not in raw:
        raw = raw.replace(",", ".")
    try:
        result = float(raw)
    except ValueError as exc:
        raise ValueError(f"{row_id}: invalid {field}={value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"{row_id}: {field} must be finite")
    return result


def resolve(label: str, catalog: Mapping[str, Any], row_id: str) -> tuple[str, str]:
    match = resolve_speaker_label(label, catalog)
    if match is None:
        raise ValueError(
            f"{row_id}: {label!r} is not an exact display name or alias in the speaker catalog."
        )
    return match["speaker_id"], match["display_name"]


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def collect_anchors(
    scene1_csv: Path, scene2_csv: Path, scene3_csv: Path,
    catalog_path: Path, minimum_seconds: float,
) -> tuple[list[Anchor], dict[str, Any]]:
    catalog = load_speaker_catalog(catalog_path)
    anchors: list[Anchor] = []
    excluded: Counter[str] = Counter()
    counts: Counter[str] = Counter()

    for row in read_rows(scene1_csv):
        rid = (row.get("utterance_id") or "").strip() or "scene1_row"
        if (row.get("alignment_status") or "").casefold() != "manual_verified":
            excluded["scene1_unreviewed"] += 1
            continue
        if (row.get("reference_type") or "") != "single_speaker_speech":
            excluded["scene1_overlap_or_event"] += 1
            continue
        label = (row.get("character_names") or "").strip()
        if not label or ";" in label:
            excluded["scene1_missing_or_multiple_speakers"] += 1
            continue
        sid, name = resolve(label, catalog, rid)
        start, end = number(row.get("start"), "start", rid), number(row.get("end"), "end", rid)
        if end <= start:
            raise ValueError(f"{rid}: end must be after start")
        if end - start < minimum_seconds:
            excluded["scene1_short"] += 1
            continue
        anchors.append(Anchor(
            f"scene1_{rid}", "scene1", sid, name, "scene1", start, end,
            "scene1_channel03", display_path(scene1_csv), rid,
        ))
        counts["scene1"] += 1

    # The verified manifest also contains three scene-1 controls. They are
    # omitted here because scene 1 already has the larger manual transcript.
    for row in read_rows(scene2_csv):
        rid = (row.get("anchor_id") or "").strip() or "scene2_row"
        if (row.get("identity_verified") or "").casefold() not in {"yes", "true", "1"}:
            excluded["scene2_unverified"] += 1
            continue
        if (row.get("scene_id") or "") != "scene2" or (row.get("source_key") or "") != "scene2":
            excluded["scene2_non_scene2_manifest_row"] += 1
            continue
        label = (row.get("character_id") or "").strip()
        sid, name = resolve(label, catalog, rid)
        start = number(row.get("start_seconds"), "start_seconds", rid)
        end = number(row.get("end_seconds"), "end_seconds", rid)
        if end <= start:
            raise ValueError(f"{rid}: end must be after start")
        if end - start < minimum_seconds:
            excluded["scene2_short"] += 1
            continue
        anchors.append(Anchor(
            rid, "scene2", sid, name, "scene2", start, end,
            (row.get("acoustic_condition") or "scene2_reviewed").strip(),
            display_path(scene2_csv), rid,
        ))
        counts["scene2"] += 1

    for row in read_rows(scene3_csv):
        rid = (row.get("utterance_id") or "").strip() or "scene3_row"
        if (row.get("alignment_status") or "").casefold() != "manual_verified":
            excluded["scene3_unreviewed"] += 1
            continue
        if (row.get("reference_type") or "") != "single_speaker_speech":
            excluded["scene3_overlap_or_event"] += 1
            continue
        label = (row.get("character_names") or "").strip()
        if not label or ";" in label:
            excluded["scene3_missing_or_multiple_speakers"] += 1
            continue
        sid, name = resolve(label, catalog, rid)
        start, end = number(row.get("start"), "start", rid), number(row.get("end"), "end", rid)
        if end <= start:
            raise ValueError(f"{rid}: end must be after start")
        if end - start < minimum_seconds:
            excluded["scene3_short"] += 1
            continue
        anchors.append(Anchor(
            f"scene3_{rid}", "scene3", sid, name, "scene3", start, end,
            "scene3_channel03", display_path(scene3_csv), rid,
        ))
        counts["scene3"] += 1

    ids = [item.anchor_id for item in anchors]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate anchor IDs found.")
    for required in ("scene1", "scene2", "scene3"):
        if not counts[required]:
            raise RuntimeError(f"No eligible anchors were found for {required}.")
    return anchors, {
        "minimum_anchor_seconds": minimum_seconds,
        "anchors_by_scene": dict(counts),
        "exclusions": dict(excluded),
        "gallery_scene": "scene1",
        "query_scenes": ["scene2", "scene3"],
    }


def load_sources(paths: Mapping[str, Path], anchors: Sequence[Anchor]):
    audio: dict[str, np.ndarray] = {}
    metadata: dict[str, dict[str, Any]] = {}
    for key, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{key} audio not found: {path}")
        waveform, info = load_mono_audio(path, target_sample_rate=TARGET_SAMPLE_RATE)
        audio[key], metadata[key] = waveform, info
        print(f"{key}: {info['duration_seconds']:.2f}s, {info['source_sample_rate']} Hz, mono")
    for item in anchors:
        if item.source_key not in audio:
            raise ValueError(f"{item.anchor_id}: missing source {item.source_key}")
        duration = len(audio[item.source_key]) / TARGET_SAMPLE_RATE
        if item.start < 0 or item.end > duration + 1e-4:
            raise ValueError(
                f"{item.anchor_id}: {item.start:.3f}-{item.end:.3f}s outside "
                f"{item.source_key} duration {duration:.3f}s"
            )
    return audio, metadata


def extract_embeddings(anchors: Sequence[Anchor], audio: Mapping[str, np.ndarray], embedder):
    successful: list[Anchor] = []
    vectors: dict[str, np.ndarray] = {}
    failures: list[dict[str, str]] = []
    for index, item in enumerate(anchors, 1):
        try:
            vector = np.asarray(embedder.embed(
                audio[item.source_key], item.start, item.end,
                sample_rate=TARGET_SAMPLE_RATE,
            ), dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(vector))
            if not vector.size or not np.isfinite(vector).all() or norm <= 1e-12:
                raise ValueError("empty, non-finite, or zero-length embedding")
            vectors[item.anchor_id] = vector / norm
            successful.append(item)
        except Exception as exc:
            failures.append({"anchor_id": item.anchor_id, "error": f"{type(exc).__name__}: {exc}"})
        if index == 1 or index % 10 == 0 or index == len(anchors):
            print(f"  embeddings {index}/{len(anchors)}; successful={len(successful)}")
    dimensions = {len(value) for value in vectors.values()}
    if len(dimensions) != 1:
        raise RuntimeError(f"Expected one embedding dimension, received {sorted(dimensions)}")
    return successful, vectors, failures


def score_stats(values: Sequence[float]) -> dict[str, Any]:
    data = np.asarray(values, dtype=np.float64)
    if not data.size:
        return {"count": 0, "mean": None, "median": None, "std": None, "min": None, "max": None}
    return {
        "count": int(data.size),
        "mean": round(float(np.mean(data)), 6),
        "median": round(float(np.median(data)), 6),
        "std": round(float(np.std(data)), 6),
        "min": round(float(np.min(data)), 6),
        "max": round(float(np.max(data)), 6),
    }


def pairwise(anchors: Sequence[Anchor], vectors: Mapping[str, np.ndarray]):
    rows = []
    groups: dict[str, list[float]] = defaultdict(list)
    for left, right in itertools.combinations(anchors, 2):
        same = left.speaker_id == right.speaker_id
        same_scene = left.scene == right.scene
        group = (
            "same_speaker_same_scene" if same and same_scene else
            "same_speaker_cross_scene" if same else
            "different_speaker_same_scene" if same_scene else
            "different_speaker_cross_scene"
        )
        score = float(np.dot(vectors[left.anchor_id], vectors[right.anchor_id]))
        groups[group].append(score)
        rows.append({
            "anchor_a": left.anchor_id, "speaker_a": left.speaker_name, "scene_a": left.scene,
            "condition_a": left.condition, "anchor_b": right.anchor_id,
            "speaker_b": right.speaker_name, "scene_b": right.scene,
            "condition_b": right.condition, "comparison_group": group,
            "same_speaker": str(same).lower(), "cosine_similarity": round(score, 6),
        })
    return rows, {key: score_stats(value) for key, value in sorted(groups.items())}


def gallery_evaluation(anchors: Sequence[Anchor], vectors: Mapping[str, np.ndarray]):
    members: dict[str, list[Anchor]] = defaultdict(list)
    for item in anchors:
        if item.scene == "scene1":
            members[item.speaker_id].append(item)
    gallery: dict[str, np.ndarray] = {}
    names: dict[str, str] = {}
    for sid, items in members.items():
        matrix = np.stack([vectors[item.anchor_id] for item in items])
        weights = np.asarray([min(item.duration, 4.0) for item in items], dtype=np.float64)
        center = np.average(matrix, axis=0, weights=weights)
        norm = float(np.linalg.norm(center))
        if not np.isfinite(norm) or norm <= 1e-12:
            raise RuntimeError(f"Invalid gallery centroid for {sid}")
        gallery[sid] = (center / norm).astype(np.float32)
        names[sid] = items[0].speaker_name

    rows = []
    for item in anchors:
        if item.scene == "scene1":
            continue
        scores = sorted(
            ((sid, float(np.dot(vectors[item.anchor_id], center))) for sid, center in gallery.items()),
            key=lambda pair: pair[1], reverse=True,
        )
        top_id, top_score = scores[0]
        second_id, second_score = scores[1] if len(scores) > 1 else ("", None)
        known = item.speaker_id in gallery
        correct = known and top_id == item.speaker_id
        rows.append({
            "query_anchor_id": item.anchor_id, "query_scene": item.scene,
            "true_speaker_id": item.speaker_id, "true_speaker": item.speaker_name,
            "query_condition": item.condition, "duration_seconds": round(item.duration, 3),
            "is_gallery_known_speaker": str(known).lower(),
            "top_candidate_id": top_id, "top_candidate": names[top_id],
            "top_cosine": round(top_score, 6),
            "runner_up_candidate_id": second_id,
            "runner_up_candidate": names.get(second_id, ""),
            "runner_up_cosine": round(second_score, 6) if second_score is not None else "",
            "top1_margin": round(top_score - second_score, 6) if second_score is not None else "",
            "top1_correct": str(bool(correct)).lower() if known else "",
            "posthoc_status": "known_correct" if correct else "known_misidentified" if known else "open_set_unknown",
            "decision": "rank_only_no_identity_assignment",
        })

    known = [row for row in rows if row["is_gallery_known_speaker"] == "true"]
    unknown = [row for row in rows if row["is_gallery_known_speaker"] == "false"]
    summary = {
        "gallery_scene": "scene1",
        "gallery_speaker_count": len(gallery),
        "gallery_anchor_count": sum(len(items) for items in members.values()),
        "gallery_members": {
            sid: {"display_name": names[sid], "anchor_count": len(items),
                  "speech_seconds": round(sum(item.duration for item in items), 3)}
            for sid, items in sorted(members.items())
        },
        "query_count": len(rows),
        "known_speaker_query_count": len(known),
        "known_speaker_top1_accuracy": (
            round(sum(row["top1_correct"] == "true" for row in known) / len(known), 6) if known else None
        ),
        "open_set_unknown_query_count": len(unknown),
        "known_top_score_stats": score_stats([float(row["top_cosine"]) for row in known]),
        "unknown_top_score_stats": score_stats([float(row["top_cosine"]) for row in unknown]),
        "known_margin_stats": score_stats([float(row["top1_margin"]) for row in known if row["top1_margin"] != ""]),
    }
    return rows, summary


def threshold_sweep(queries: Sequence[Mapping[str, Any]]):
    known = [row for row in queries if row["is_gallery_known_speaker"] == "true"]
    unknown = [row for row in queries if row["is_gallery_known_speaker"] == "false"]
    rows = []
    for threshold in np.arange(0.35, 0.951, 0.05):
        tp = fp = fn = unknown_fp = 0
        for row in known:
            accepted = float(row["top_cosine"]) >= threshold
            correct = row["top1_correct"] == "true"
            if accepted and correct:
                tp += 1
            else:
                fn += 1
                if accepted:
                    fp += 1
        for row in unknown:
            if float(row["top_cosine"]) >= threshold:
                fp += 1
                unknown_fp += 1
        rows.append({
            "threshold": round(float(threshold), 3), "true_positive_known": tp,
            "false_positive_total": fp, "false_negative_known": fn,
            "known_query_count": len(known), "unknown_query_count": len(unknown),
            "unknown_false_accepts": unknown_fp,
            "known_recall": round(tp / len(known), 6) if known else "",
            "unknown_reject_rate": round((len(unknown) - unknown_fp) / len(unknown), 6) if unknown else "",
            "purpose": "exploratory_only_not_a_calibrated_threshold",
        })
    return rows


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str] = ()):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else list(columns)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if fields:
            writer.writeheader()
            writer.writerows(rows)


def anchor_rows(anchors: Sequence[Anchor]):
    return [{
        "anchor_id": item.anchor_id, "scene_id": item.scene,
        "speaker_id_posthoc": item.speaker_id, "speaker_name_posthoc": item.speaker_name,
        "source_key": item.source_key, "start_seconds": round(item.start, 3),
        "end_seconds": round(item.end, 3), "duration_seconds": round(item.duration, 3),
        "acoustic_condition": item.condition, "annotation_source": item.annotation_source,
        "annotation_id": item.annotation_id,
    } for item in anchors]


def write_report(path: Path, summary: Mapping[str, Any]):
    gallery = summary["scene1_gallery_evaluation"]
    lines = [
        "# ERes2Net three-scene cross-scene validation", "",
        f"Status: {summary['status']}",
        f"Model: {summary['model']['model_id']}",
        f"Embedding dimension: {summary['model']['embedding_dimension']}",
        f"Minimum anchor duration: {summary['inventory']['minimum_anchor_seconds']:.2f}s", "",
        "## Successful anchors", "",
        "| Scene | Count |", "|---|---:|",
    ]
    for scene in ("scene1", "scene2", "scene3"):
        lines.append(f"| {scene} | {summary['successful_anchors_by_scene'].get(scene, 0)} |")
    lines.extend(["", f"Embedding failures: {summary['embedding_failures']}. See embedding_failures.csv.", "",
        "## Pairwise cosine distributions", "",
        "| Comparison | N | Mean | Median | Min | Max |", "|---|---:|---:|---:|---:|---:|"])
    for group, stats in summary["pairwise_cosine"].items():
        lines.append(f"| {group} | {stats['count']} | {stats['mean']} | {stats['median']} | {stats['min']} | {stats['max']} |")
    lines.extend([
        "", "## Scene-1 gallery against held-out scenes", "",
        f"- Gallery speakers: {gallery['gallery_speaker_count']}",
        f"- Gallery anchors: {gallery['gallery_anchor_count']}",
        f"- Held-out queries: {gallery['query_count']}",
        f"- Known-speaker queries: {gallery['known_speaker_query_count']}",
        f"- Known-speaker top-1 accuracy: {gallery['known_speaker_top1_accuracy']}",
        f"- Open-set unknown queries: {gallery['open_set_unknown_query_count']}",
        f"- Known top-score stats: {gallery['known_top_score_stats']}",
        f"- Unknown top-score stats: {gallery['unknown_top_score_stats']}",
        "", "## Interpretation safeguards", "",
        "- Embeddings are extracted from audio intervals only; labels are attached afterwards for scoring.",
        "- Scene 1 is the gallery. Scene 2 and scene 3 are held-out query scenes.",
        "- Scene 2 contains only owner-confirmed Donovan/Lincoln crops; its entire scene is not claimed to be fully annotated.",
        "- Overlap, multi-speaker rows, non-speech events, and short utterances are excluded.",
        "- The threshold sweep is exploratory and must not be copied into project.json.",
        "- Pairwise comparisons are correlated within speakers/scenes; pair counts are not independent observations.",
        "- No automatic identity assignment or Registry v2 update was performed.",
        "", "The embeddings.npz file contains voice-derived biometric data and is intentionally ignored by Git. Do not commit it.", ""
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def run(args):
    source_paths = {"scene1": args.scene1_audio, "scene2": args.scene2_audio, "scene3": args.scene3_audio}
    anchors, inventory = collect_anchors(
        args.scene1_references, args.scene2_anchors, args.scene3_references,
        args.speaker_catalog, args.min_anchor_seconds,
    )
    audio, metadata = load_sources(source_paths, anchors)
    print("Anchor inventory:", inventory["anchors_by_scene"])
    print("Excluded annotation rows:", inventory["exclusions"])
    if args.validate_only:
        print("VALIDATION-ONLY PASSED: labels, mono audio sources, and timestamp bounds are valid.")
        return 0

    print(f"Loading ERes2Net: {args.model}")
    embedder = create_embedding_adapter(
        "sherpa_onnx", model_path=args.model, num_threads=args.threads,
        sample_rate=TARGET_SAMPLE_RATE,
        model_id="3dspeaker_speech_eres2net_sv_en_voxceleb_16k",
    )
    successful, vectors, failures = extract_embeddings(anchors, audio, embedder)
    if len({len(value) for value in vectors.values()}) != 1:
        raise RuntimeError("ERes2Net returned inconsistent embedding dimensions.")

    pair_rows, pair_summary = pairwise(successful, vectors)
    query_rows, gallery_summary = gallery_evaluation(successful, vectors)
    sweep = threshold_sweep(query_rows)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "anchors.csv", anchor_rows(successful))
    write_csv(output / "pairwise_cosine.csv", pair_rows)
    write_csv(output / "scene1_gallery_queries.csv", query_rows)
    write_csv(output / "exploratory_threshold_sweep.csv", sweep)
    write_csv(output / "embedding_failures.csv", failures, ("anchor_id", "error"))

    ids = [item.anchor_id for item in successful]
    matrix = np.stack([vectors[key] for key in ids])
    np.savez_compressed(output / "embeddings.npz", anchor_ids=np.asarray(ids, dtype=str), embeddings=matrix)

    summary = {
        "schema_version": 1,
        "experiment": "eres2net_three_scene_cross_scene_validation",
        "status": "completed_with_embedding_failures" if failures else "completed",
        "model": {
            "backend": "sherpa_onnx", "model_id": "3dspeaker_speech_eres2net_sv_en_voxceleb_16k",
            "model_file": args.model.name, "embedding_dimension": int(matrix.shape[1]),
            "sample_rate_hz": TARGET_SAMPLE_RATE, "normalization": "l2",
        },
        "inventory": inventory,
        "successful_anchors_by_scene": dict(Counter(item.scene for item in successful)),
        "successful_anchor_count": len(successful), "embedding_failures": len(failures),
        "audio_sources": {
            key: {
                "duration_seconds": value["duration_seconds"],
                "source_sample_rate": value["source_sample_rate"],
                "source_channels": value["source_channels"],
                "resampling": value["resampling"],
            } for key, value in metadata.items()
        },
        "pairwise_cosine": pair_summary,
        "scene1_gallery_evaluation": gallery_summary,
        "exploratory_threshold_sweep": sweep,
        "limitations": [
            "Cosine similarity is not a probability.",
            "Pairwise scores are correlated within scenes and speakers.",
            "Only three Mafia III scenes are included; no external game is represented.",
            "Threshold sweep is descriptive and is not production calibration.",
            "Scene 2 contributes only manually confirmed Donovan and Lincoln crops.",
            "No automatic identity assignment or registry update was performed.",
        ],
        "registry_modified": False,
        "identity_assignment_performed": False,
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(output / "report.md", summary)
    print("\nCOMPLETE")
    print(f"Successful anchors: {len(successful)}/{len(anchors)}")
    print(f"Pairwise comparisons: {len(pair_rows)}")
    print(f"Known-speaker top-1 accuracy: {gallery_summary['known_speaker_top1_accuracy']}")
    print(f"Open-set unknown queries: {gallery_summary['open_set_unknown_query_count']}")
    print(f"Report: {output / 'report.md'}")
    print("No identities were assigned and Registry v2 was not changed.")
    return 0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate the existing ERes2Net speaker model across the three manually reviewed Mafia III scenes."
    )
    parser.add_argument("--scene1-audio", type=Path, default=SCENE1_AUDIO)
    parser.add_argument("--scene2-audio", type=Path, default=SCENE2_AUDIO)
    parser.add_argument("--scene3-audio", type=Path, default=SCENE3_AUDIO)
    parser.add_argument("--scene1-references", type=Path, default=SCENE1_CSV)
    parser.add_argument("--scene2-anchors", type=Path, default=SCENE2_CSV)
    parser.add_argument("--scene3-references", type=Path, default=SCENE3_CSV)
    parser.add_argument("--speaker-catalog", type=Path, default=CATALOG)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--min-anchor-seconds", type=float, default=1.5)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be >= 1")
    if not math.isfinite(args.min_anchor_seconds) or args.min_anchor_seconds < 1.0:
        parser.error("--min-anchor-seconds must be >= 1.0")
    return args


def main():
    args = parse_args()
    try:
        return run(args)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
