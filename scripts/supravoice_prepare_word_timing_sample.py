#!/usr/bin/env python3
"""Prepare a deterministic word-boundary annotation sample without exposing model timestamps."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from supravoice.evaluation.word_timing import normalize_word_token


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read JSON {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def _read_transcript(path: Path) -> dict[str, dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        line_id = str(row.get("line_id") or "").strip()
        if not line_id or line_id in result:
            raise ValueError(f"Transcript has empty or duplicate line_id: {line_id!r}")
        text = str(row.get("corrected_text") or row.get("text") or "").strip()
        try:
            start, end = float(row["start"]), float(row["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{line_id}: invalid source utterance bounds") from exc
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            raise ValueError(f"{line_id}: expected finite 0 <= start < end")
        result[line_id] = {"text": text, "start": start, "end": end}
    return result


def _build_words(alignment: dict[str, Any], transcript: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    audio = alignment.get("audio") or {}
    duration = float(audio.get("duration_seconds") or 0)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Alignment JSON must declare audio.duration_seconds > 0")
    words = []
    seen_lines: set[str] = set()
    for record in alignment.get("aligned_records") or []:
        line_id = str(record.get("line_id") or "").strip()
        if not line_id or line_id in seen_lines:
            raise ValueError(f"Alignment has empty or duplicate line_id: {line_id!r}")
        seen_lines.add(line_id)
        if line_id not in transcript:
            raise ValueError(f"Alignment line {line_id} is missing from corrected transcript")
        if str(record.get("source_text") or "").strip() != transcript[line_id]["text"]:
            raise ValueError(f"Corrected transcript/alignment text mismatch for {line_id}")
        for word_index, word in enumerate(record.get("words") or []):
            try:
                start, end = float(word["start"]), float(word["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
                continue
            score = word.get("alignment_score")
            try:
                score = None if score is None else float(score)
            except (TypeError, ValueError):
                score = None
            words.append({
                "key": (line_id, word_index),
                "line_id": line_id,
                "word_index": word_index,
                "token": str(word.get("word") or ""),
                "prediction_start": start,
                "prediction_end": end,
                "alignment_score": score,
                "line_start": transcript[line_id]["start"],
                "line_end": transcript[line_id]["end"],
                "transcript_text": transcript[line_id]["text"],
            })
    if not words:
        raise ValueError("Alignment JSON contains no valid timestamped words")
    return words


def _lcg_shuffle(items: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Small fixed PRNG to keep the sample identical across Python versions."""
    state = seed & 0xFFFFFFFF
    result = list(items)

    def random_value() -> float:
        nonlocal state
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        return state / 4294967296.0

    for index in range(len(result) - 1, 0, -1):
        swap = int(random_value() * (index + 1))
        result[index], result[swap] = result[swap], result[index]
    return result


def _confirmed_overlap_words(words: list[dict[str, Any]], review: dict[str, Any] | None) -> list[dict[str, Any]]:
    if review is None:
        return []
    by_line: dict[str, list[dict[str, Any]]] = {}
    for word in words:
        by_line.setdefault(word["line_id"], []).append(word)
    selected, seen = [], set()
    for item in review.get("word_overlap_reviews") or []:
        if item.get("decision") != "confirmed_overlap":
            continue
        lines, tokens = item.get("lines") or [], item.get("words") or []
        if len(lines) != len(tokens):
            raise ValueError(f"{item.get('review_id')}: malformed overlap review")
        for line_id, token in zip(lines, tokens):
            matches = [
                word for word in by_line.get(str(line_id), [])
                if normalize_word_token(word["token"]) == normalize_word_token(token)
                and word["key"] not in seen
            ]
            if not matches:
                raise ValueError(f"Cannot map owner-confirmed overlap token {line_id}/{token}")
            selected.append(matches[0])
            seen.add(matches[0]["key"])
    return selected


def select_word_timing_sample(
    words: list[dict[str, Any]],
    *,
    audio_duration: float,
    overlap_review: dict[str, Any] | None = None,
    representative_count: int = 60,
    challenge_count: int = 30,
    time_bins: int = 10,
    seed: int = 20261220,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if representative_count <= 0 or challenge_count <= 0 or time_bins <= 0:
        raise ValueError("Sample sizes and time_bins must be positive")
    if representative_count % time_bins:
        raise ValueError("representative_count must be divisible by time_bins")
    per_bin = representative_count // time_bins
    challenge: dict[tuple[str, int], dict[str, Any]] = {}

    def add(word: dict[str, Any], tag: str) -> None:
        current = challenge.setdefault(word["key"], {**word, "tags": []})
        if tag not in current["tags"]:
            current["tags"].append(tag)

    owner_overlap = _confirmed_overlap_words(words, overlap_review)
    overlap_keys = {item["key"] for item in owner_overlap}
    by_score = sorted(
        (item for item in words if item["alignment_score"] is not None),
        key=lambda x: (x["alignment_score"], x["prediction_start"], x["line_id"], x["word_index"]),
    )
    # The default Scene 3 design reserves 15 cases for low alignment scores.
    low_target = min(15, max(0, challenge_count - len(owner_overlap)))
    for item in [x for x in by_score if x["key"] not in overlap_keys][:low_target]:
        add(item, "low_alignment_score")
    for item in owner_overlap:
        add(item, "owner_confirmed_overlap")

    short_target = min(5, max(0, challenge_count - len(challenge)))
    short_words = sorted(
        (x for x in words if x["key"] not in challenge and x["prediction_end"] - x["prediction_start"] < 0.1000001),
        key=lambda x: (x["prediction_end"] - x["prediction_start"], x["prediction_start"], x["line_id"], x["word_index"]),
    )
    for item in short_words[:short_target]:
        add(item, "short_predicted_duration")

    names = re.compile(r"^(marcano|thomas|burke|donovan|lincoln|sammy|cassandra|senator|blake|sal)$", re.I)
    lexical = sorted(
        (
            x for x in words
            if x["key"] not in challenge
            and ("'" in x["token"] or "’" in x["token"]
                 or names.fullmatch(re.sub(r"[.,!?;:]+$", "", x["token"])))
        ),
        key=lambda x: (x["prediction_start"], x["line_id"], x["word_index"]),
    )
    for item in lexical[:max(0, min(3, challenge_count - len(challenge)))]:
        add(item, "lexical_stress")

    for item in by_score:
        if len(challenge) >= challenge_count:
            break
        if item["key"] not in challenge:
            add(item, "deterministic_fill")
    for item in sorted(words, key=lambda x: (x["prediction_start"], x["line_id"], x["word_index"])):
        if len(challenge) >= challenge_count:
            break
        if item["key"] not in challenge:
            add(item, "deterministic_fill")
    if len(challenge) != challenge_count:
        raise ValueError(f"Could not select {challenge_count} unique challenge words")

    challenge_keys = set(challenge)
    representative = []
    for bin_index in range(time_bins):
        lower, upper = audio_duration * bin_index / time_bins, audio_duration * (bin_index + 1) / time_bins
        pool = [
            item for item in words
            if item["key"] not in challenge_keys
            and lower <= item["prediction_start"] < (upper + 1e-9 if bin_index == time_bins - 1 else upper)
        ]
        chosen = _lcg_shuffle(pool, seed + bin_index)[:per_bin]
        if len(chosen) != per_bin:
            raise ValueError(f"Time bin {bin_index + 1} has only {len(chosen)} eligible words; need {per_bin}")
        representative.extend({**item, "time_bin": bin_index + 1, "tags": []} for item in chosen)

    selected = [
        {**item, "sample_partition": "representative", "sample_bin": f"time_bin_{item['time_bin']:02d}"}
        for item in representative
    ] + [
        {**item, "sample_partition": "challenge", "sample_bin": "challenge_mix"}
        for item in challenge.values()
    ]
    selected.sort(key=lambda x: (x["prediction_start"], x["line_id"], x["word_index"]))
    if len(selected) != representative_count + challenge_count:
        raise ValueError("Unexpected selected sample size")
    tag_counts: dict[str, int] = {}
    for item in challenge.values():
        for tag in item["tags"]:
            tag_counts[tag] = tag_counts.get(tag, 0) + 1
    return selected, {
        "representative_count": len(representative),
        "challenge_count": len(challenge),
        "seed": seed,
        "time_bins": time_bins,
        "representative_per_bin": per_bin,
        "challenge_tag_counts": tag_counts,
        "challenge_items": [
            {"line_id": x["line_id"], "word_index": x["word_index"], "token": x["token"], "tags": x["tags"]}
            for x in sorted(challenge.values(), key=lambda y: (y["prediction_start"], y["line_id"], y["word_index"]))
        ],
    }


def prepare_sample(
    alignment_path: str | Path,
    transcript_path: str | Path,
    output_csv: str | Path,
    manifest_path: str | Path,
    *,
    overlap_review_path: str | Path | None = None,
    scene_id: str = "scene",
    source_audio: str | None = None,
    seed: int = 20261220,
    context_padding: float = 0.35,
    overwrite: bool = False,
) -> dict[str, Any]:
    alignment_path, transcript_path = Path(alignment_path), Path(transcript_path)
    output_csv, manifest_path = Path(output_csv), Path(manifest_path)
    if not overwrite and (output_csv.exists() or manifest_path.exists()):
        raise FileExistsError("Output already exists; use --overwrite only before manual annotation begins")
    alignment = _read_json(alignment_path)
    transcript = _read_transcript(transcript_path)
    words = _build_words(alignment, transcript)
    review = _read_json(Path(overlap_review_path)) if overlap_review_path else None
    duration = float(alignment["audio"]["duration_seconds"])
    if not math.isfinite(context_padding) or context_padding < 0:
        raise ValueError("context_padding must be finite and non-negative")
    selected, design = select_word_timing_sample(words, audio_duration=duration, overlap_review=review, seed=seed)
    audio_name = source_audio or alignment["audio"].get("source_file") or "source_audio.wav"
    if source_audio is None and "/" not in audio_name and "\\" not in audio_name:
        audio_name = f"samples/{audio_name}"
    headers = [
        "annotation_id", "sample_partition", "sample_bin", "scene_id", "line_id", "word_index",
        "token", "transcript_text", "source_audio", "line_start_seconds", "line_end_seconds",
        "context_start_seconds", "context_end_seconds", "reference_start_seconds",
        "reference_end_seconds", "reference_status", "reviewer", "notes",
    ]
    rows = []
    for index, item in enumerate(selected, start=1):
        rows.append({
            "annotation_id": f"{scene_id}_WT{index:03d}",
            "sample_partition": item["sample_partition"], "sample_bin": item["sample_bin"],
            "scene_id": scene_id, "line_id": item["line_id"], "word_index": item["word_index"],
            "token": item["token"], "transcript_text": item["transcript_text"],
            "source_audio": audio_name,
            "line_start_seconds": f"{item['line_start']:.3f}", "line_end_seconds": f"{item['line_end']:.3f}",
            "context_start_seconds": f"{max(0.0, item['line_start'] - context_padding):.3f}",
            "context_end_seconds": f"{min(duration, item['line_end'] + context_padding):.3f}",
            "reference_start_seconds": "", "reference_end_seconds": "",
            "reference_status": "pending", "reviewer": "", "notes": "",
        })
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = output_csv.with_suffix(output_csv.suffix + ".tmp")
    with tmp_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp_csv.replace(output_csv)
    manifest = {
        "schema_version": 1,
        "artifact_type": "independent_word_timing_annotation_sample",
        "scene_id": scene_id,
        "status": "awaiting_manual_annotation",
        "source_audio": audio_name,
        "timebase": "Original extracted source-audio timeline in seconds.",
        "source_artifacts": {
            "alignment_file": alignment_path.as_posix(),
            "transcript_file": transcript_path.as_posix(),
            "overlap_review_file": str(overlap_review_path) if overlap_review_path else None,
        },
        "model": {key: alignment.get(key) for key in ("model", "backend", "language", "device")},
        "sample_design": {
            "total_aligned_words_available": len(words),
            **design,
            "representative_sampling": "Equal-duration timeline stratification; deterministic sampling without replacement per bin.",
            "challenge_sampling": "Low alignment-score examples, owner-confirmed overlaps, very short predicted durations, and lexical stress cases.",
            "predicted_word_timestamps_and_scores_omitted_from_annotation_csv": True,
        },
        "annotation_policy": {
            "reference_fields": ["reference_start_seconds", "reference_end_seconds"],
            "status_field": "reference_status",
            "allowed_statuses": ["pending", "verified", "ambiguous", "not_present"],
            "do_not_consult_alignment_json_while_manually_annotating": True,
            "overlapping_reference_intervals_are_allowed": True,
        },
        "annotation_csv": output_csv.as_posix(),
    }
    tmp_json = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    tmp_json.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_json.replace(manifest_path)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare a deterministic, blinded word-timing annotation sample.")
    parser.add_argument("--alignment", required=True)
    parser.add_argument("--transcript", required=True, help="corrected dialogue CSV")
    parser.add_argument("--overlap-review")
    parser.add_argument("--output", required=True, help="annotation CSV")
    parser.add_argument("--manifest-output", required=True, help="sampling manifest JSON")
    parser.add_argument("--scene-id", default="scene")
    parser.add_argument("--source-audio")
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--context-padding", type=float, default=0.35)
    parser.add_argument("--overwrite", action="store_true", help="overwrite only before any manual labels have been entered")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        result = prepare_sample(
            args.alignment, args.transcript, args.output, args.manifest_output,
            overlap_review_path=args.overlap_review, scene_id=args.scene_id,
            source_audio=args.source_audio, seed=args.seed,
            context_padding=args.context_padding, overwrite=args.overwrite,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "annotation_csv": result["annotation_csv"],
        "representative_count": result["sample_design"]["representative_count"],
        "challenge_count": result["sample_design"]["challenge_count"],
        "challenge_tag_counts": result["sample_design"]["challenge_tag_counts"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
