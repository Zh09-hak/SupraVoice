from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score diarization outputs against the SupraVoice manual reference."
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("reference/fmv_0200_channel03_reference_candidates.csv"),
    )
    parser.add_argument(
        "--prediction",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="Prediction file. Repeat for each system. Supports RTTM, ECAPA audit JSON, and Pyannote JSON.",
    )
    parser.add_argument(
        "--status",
        choices=("auto_matched", "manual_verified", "all"),
        default="manual_verified",
        help="Reference alignment status to score (default: manual_verified). Use auto_matched only for provisional rows.",
    )
    parser.add_argument("--min-overlap-ratio", type=float, default=0.20)
    parser.add_argument("--ambiguity-ratio", type=float, default=0.15)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/diarization_benchmark/pilot_metrics.json"),
    )
    return parser.parse_args()


def read_reference(path: Path, status: str) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    selected = []
    for row in rows:
        if row.get("reference_type") != "single_speaker_speech":
            continue
        if status != "all" and row.get("alignment_status") != status:
            continue
        try:
            start = float(row["start"])
            end = float(row["end"])
            speaker = row["character_ids"].split(";")[0].strip()
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        if end <= start or not speaker:
            continue
        row["start"] = start
        row["end"] = end
        row["reference_speaker"] = speaker
        row["duration"] = end - start
        selected.append(row)

    if not selected:
        raise ValueError(
            f"No eligible reference utterances found for status={status!r}. "
            "Review the reference CSV or use --status auto_matched for a provisional run."
        )
    return selected


def load_rttm(path: Path) -> list[dict[str, Any]]:
    segments = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) < 8 or parts[0] != "SPEAKER":
                raise ValueError(f"Invalid RTTM row {line_number} in {path}")
            start = float(parts[3])
            duration = float(parts[4])
            segments.append({
                "start": start,
                "end": start + duration,
                "speaker": parts[7],
            })
    return segments


def load_json_segments(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        data = json.load(handle)

    if isinstance(data, dict) and isinstance(data.get("segments"), list):
        raw = data["segments"]
    elif isinstance(data, dict) and isinstance(data.get("speaker_diarization"), list):
        raw = data["speaker_diarization"]
    elif (
        isinstance(data, dict)
        and data
        and all(
            isinstance(item, dict)
            and "start" in item
            and ("end" in item or "stop" in item)
            and "speaker" in item
            for item in data.values()
        )
    ):
        # 3D-Speaker result format: {segment_key: {start, stop, speaker}}.
        raw = list(data.values())
    else:
        raise ValueError(
            f"Unsupported JSON structure in {path}. Expected 'segments', "
            "'speaker_diarization', or a segment-keyed mapping."
        )

    segments = []
    for item in raw:
        try:
            start = float(item["start"])
            end = float(item.get("end", item.get("stop")))
        except (KeyError, TypeError, ValueError):
            continue
        speaker = item.get("speaker")
        speaker_text = None if speaker is None else str(speaker)
        if speaker_text in {"-1", "None", ""}:
            speaker_text = None
        segments.append({"start": start, "end": end, "speaker": speaker_text})
    return segments


def load_prediction(spec: str) -> tuple[str, list[dict[str, Any]]]:
    if "=" not in spec:
        raise ValueError(f"Prediction must be NAME=PATH, got: {spec}")
    name, raw_path = spec.split("=", 1)
    name = name.strip()
    path = Path(raw_path.strip())
    if not name:
        raise ValueError(f"Empty prediction name in: {spec}")
    if not path.is_file():
        raise FileNotFoundError(f"Prediction file not found: {path}")
    if path.suffix.lower() == ".rttm":
        return name, load_rttm(path)
    if path.suffix.lower() == ".json":
        return name, load_json_segments(path)
    raise ValueError(f"Unsupported prediction extension: {path.suffix}")


def merge_length(intervals: list[tuple[float, float]]) -> float:
    clean = sorted((a, b) for a, b in intervals if b > a)
    if not clean:
        return 0.0
    total = 0.0
    start, end = clean[0]
    for next_start, next_end in clean[1:]:
        if next_start > end:
            total += end - start
            start, end = next_start, next_end
        else:
            end = max(end, next_end)
    return total + end - start


def assign_speakers(
    reference: dict[str, Any],
    hypothesis: list[dict[str, Any]],
    min_overlap_ratio: float,
    ambiguity_ratio: float,
) -> dict[str, Any]:
    start, end = reference["start"], reference["end"]
    duration = end - start
    per_speaker: dict[str, list[tuple[float, float]]] = defaultdict(list)
    all_ranges = []
    attributed_ranges = []

    for segment in hypothesis:
        overlap_start = max(start, segment["start"])
        overlap_end = min(end, segment["end"])
        if overlap_end <= overlap_start:
            continue

        all_ranges.append((overlap_start, overlap_end))
        speaker = segment.get("speaker")
        if speaker is not None and str(speaker).strip():
            per_speaker[str(speaker)].append((overlap_start, overlap_end))
            attributed_ranges.append((overlap_start, overlap_end))

    speaker_seconds = {
        speaker: merge_length(ranges)
        for speaker, ranges in per_speaker.items()
    }
    ranked = sorted(speaker_seconds.items(), key=lambda item: item[1], reverse=True)
    top_speaker, top_seconds = ranked[0] if ranked else (None, 0.0)
    second_seconds = ranked[1][1] if len(ranked) > 1 else 0.0

    assigned = top_speaker if top_seconds / duration >= min_overlap_ratio else None
    return {
        "speaker": assigned,
        "top_overlap_ratio": top_seconds / duration,
        "second_overlap_ratio": second_seconds / duration,
        "ambiguous": second_seconds / duration >= ambiguity_ratio,
        "detection_seconds": merge_length(all_ranges),
        "attributed_seconds": merge_length(attributed_ranges),
    }


def b_cubed(items: list[dict[str, str]]) -> dict[str, float | int | None]:
    if not items:
        return {"n": 0, "precision": None, "recall": None, "f1": None}

    reference_groups: dict[str, list[str]] = defaultdict(list)
    predicted_groups: dict[str, list[str]] = defaultdict(list)
    for item in items:
        reference_groups[item["reference"]].append(item["predicted"])
        predicted_groups[item["predicted"]].append(item["reference"])

    precision = 0.0
    recall = 0.0
    for item in items:
        same_prediction = predicted_groups[item["predicted"]]
        same_reference = reference_groups[item["reference"]]
        precision += sum(x == item["reference"] for x in same_prediction) / len(same_prediction)
        recall += sum(x == item["predicted"] for x in same_reference) / len(same_reference)

    precision /= len(items)
    recall /= len(items)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": len(items),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def pairwise(items: list[dict[str, str]]) -> dict[str, float | int | None]:
    tp = fp = fn = 0
    for index, left in enumerate(items):
        for right in items[index + 1:]:
            same_prediction = left["predicted"] == right["predicted"]
            same_reference = left["reference"] == right["reference"]
            if same_prediction and same_reference:
                tp += 1
            elif same_prediction and not same_reference:
                fp += 1
            elif not same_prediction and same_reference:
                fn += 1

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": len(items),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def purity_scores(items: list[dict[str, str]]) -> dict[str, float | None]:
    if not items:
        return {"cluster_purity": None, "inverse_purity": None}

    predicted_groups: dict[str, Counter[str]] = defaultdict(Counter)
    reference_groups: dict[str, Counter[str]] = defaultdict(Counter)
    for item in items:
        predicted_groups[item["predicted"]][item["reference"]] += 1
        reference_groups[item["reference"]][item["predicted"]] += 1

    n = len(items)
    purity = sum(max(counts.values()) for counts in predicted_groups.values()) / n
    inverse = sum(max(counts.values()) for counts in reference_groups.values()) / n
    return {
        "cluster_purity": round(purity, 4),
        "inverse_purity": round(inverse, 4),
    }


def evaluate(
    references: list[dict[str, Any]],
    hypothesis: list[dict[str, Any]],
    min_overlap_ratio: float,
    ambiguity_ratio: float,
) -> dict[str, Any]:
    assignments = []
    for reference in references:
        assignments.append({
            "reference_row": reference,
            **assign_speakers(reference, hypothesis, min_overlap_ratio, ambiguity_ratio),
        })

    conditional = [
        {"reference": x["reference_row"]["reference_speaker"], "predicted": x["speaker"]}
        for x in assignments if x["speaker"] is not None
    ]
    end_to_end = [
        {
            "reference": x["reference_row"]["reference_speaker"],
            "predicted": x["speaker"] if x["speaker"] is not None
            else "UNASSIGNED::" + x["reference_row"]["utterance_id"],
        }
        for x in assignments
    ]

    all_reference_characters = sorted({x["reference_speaker"] for x in references})
    assigned_reference_characters = sorted({x["reference"] for x in conditional})
    predicted_clusters = sorted({x["predicted"] for x in conditional})

    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    per_character: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for assignment in assignments:
        row = assignment["reference_row"]
        predicted = assignment["speaker"] if assignment["speaker"] is not None else "UNASSIGNED"
        confusion[row["character_names"]][predicted] += 1
        per_character[row["character_names"]].append({
            "utterance_id": row["utterance_id"],
            "predicted_speaker": predicted,
            "top_overlap_ratio": round(assignment["top_overlap_ratio"], 4),
            "ambiguous": assignment["ambiguous"],
        })

    reference_seconds = sum(x["duration"] for x in references)
    detection_seconds = sum(x["detection_seconds"] for x in assignments)
    attributed_seconds = sum(x["attributed_seconds"] for x in assignments)
    assigned_count = len(conditional)

    return {
        "reference_utterances": len(references),
        "reference_characters_in_scope": all_reference_characters,
        "assigned_utterances": assigned_count,
        "utterance_coverage": round(assigned_count / len(references), 4),
        "reference_characters_with_assignment": assigned_reference_characters,
        "predicted_cluster_count": len(predicted_clusters),
        "speaker_count_error_vs_full_scope": abs(len(predicted_clusters) - len(all_reference_characters)),
        "speaker_count_error_on_assigned_subset": abs(len(predicted_clusters) - len(assigned_reference_characters)),
        "ambiguous_utterances": sum(x["ambiguous"] for x in assignments),
        "conditional": {
            "b_cubed": b_cubed(conditional),
            "pairwise": pairwise(conditional),
            **purity_scores(conditional),
        },
        "end_to_end_unassigned_as_singletons": {
            "b_cubed": b_cubed(end_to_end),
            "pairwise": pairwise(end_to_end),
        },
        "candidate_interval_overlap_only_not_true_speech_time": {
            "reference_candidate_seconds": round(reference_seconds, 3),
            "hypothesis_detection_overlap_seconds": round(detection_seconds, 3),
            "hypothesis_attributed_overlap_seconds": round(attributed_seconds, 3),
            "detection_overlap_ratio": round(detection_seconds / reference_seconds, 4) if reference_seconds else None,
            "attribution_overlap_ratio": round(attributed_seconds / reference_seconds, 4) if reference_seconds else None,
            "warning": "Candidate intervals span first-to-last aligned words and can include internal pauses. These ratios are diagnostic only, not DER or verified speech-time coverage.",
        },
        "per_character_confusion": {
            character: dict(counter) for character, counter in confusion.items()
        },
        "per_character_utterances": dict(per_character),
    }


def main() -> int:
    args = parse_args()
    if not 0 < args.min_overlap_ratio <= 1:
        raise ValueError("--min-overlap-ratio must be in (0, 1].")
    if not 0 < args.ambiguity_ratio <= 1:
        raise ValueError("--ambiguity-ratio must be in (0, 1].")

    references = read_reference(args.reference, args.status)
    reports = {}
    for spec in args.prediction:
        name, hypothesis = load_prediction(spec)
        reports[name] = {
            "hypothesis_segments": len(hypothesis),
            **evaluate(references, hypothesis, args.min_overlap_ratio, args.ambiguity_ratio),
        }

    result = {
        "protocol": "SupraVoice provisional utterance-level diarization benchmark",
        "reference_file": str(args.reference),
        "reference_status_filter": args.status,
        "provisional": args.status != "manual_verified",
        "reference_warning": (
            "WhisperX-derived candidate timestamps are not independently verified ground truth. "
            "Do not report these scores as final until the scored rows have alignment_status=manual_verified."
        ),
        "speaker_assignment_rule": {
            "method": "maximum per-speaker union overlap within each reference candidate interval",
            "minimum_overlap_ratio": args.min_overlap_ratio,
            "ambiguous_when_second_speaker_ratio_at_least": args.ambiguity_ratio,
        },
        "systems": reports,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)

    print(f"Reference utterances scored: {len(references)}")
    print(f"Reference status filter: {args.status}")
    print("PROVISIONAL: candidate timestamps are not yet manually verified." if result["provisional"] else "Manual-verified reference rows only.")
    print()
    for name, report in reports.items():
        b3 = report["conditional"]["b_cubed"]
        pw = report["conditional"]["pairwise"]
        print(
            f"{name}: assigned={report['assigned_utterances']}/{report['reference_utterances']} "
            f"coverage={report['utterance_coverage']:.1%} "
            f"B3-F1={b3['f1']} Pairwise-F1={pw['f1']} "
            f"clusters={report['predicted_cluster_count']} "
            f"ambiguous={report['ambiguous_utterances']}"
        )
    print(f"Saved: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
