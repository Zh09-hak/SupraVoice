"""Evaluate utterance-level timing against manually reviewed audio spans."""
from __future__ import annotations

import math
from typing import Any

_ALLOWED = {"pending", "verified", "ambiguous", "not_present"}
_TOLERANCES_MS = (50.0, 100.0, 200.0, 300.0, 500.0)


def _number(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be numeric") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def _boundary_summary(errors_ms: list[float]) -> dict[str, Any]:
    absolute = [abs(error) for error in errors_ms]
    if not errors_ms:
        return {
            "count": 0,
            "mae_ms": None,
            "median_absolute_error_ms": None,
            "p90_absolute_error_ms": None,
            "max_absolute_error_ms": None,
            "signed_bias_ms": None,
            "within_tolerance": {
                f"{int(tolerance)}_ms": {"count": 0, "percent": None}
                for tolerance in _TOLERANCES_MS
            },
        }
    return {
        "count": len(errors_ms),
        "mae_ms": round(sum(absolute) / len(absolute), 3),
        "median_absolute_error_ms": round(_percentile(absolute, 0.5), 3),
        "p90_absolute_error_ms": round(_percentile(absolute, 0.9), 3),
        "max_absolute_error_ms": round(max(absolute), 3),
        "signed_bias_ms": round(sum(errors_ms) / len(errors_ms), 3),
        "within_tolerance": {
            f"{int(tolerance)}_ms": {
                "count": sum(error <= tolerance for error in absolute),
                "percent": round(
                    100 * sum(error <= tolerance for error in absolute) / len(absolute), 3
                ),
            }
            for tolerance in _TOLERANCES_MS
        },
    }


def _metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
    start_errors = [item["start_error_ms"] for item in items]
    end_errors = [item["end_error_ms"] for item in items]
    return {
        "utterance_count": len(items),
        "start_boundary": _boundary_summary(start_errors),
        "end_boundary": _boundary_summary(end_errors),
        "all_boundaries": _boundary_summary(start_errors + end_errors),
        "duration_mae_ms": round(
            sum(abs(item["predicted_duration_ms"] - item["reference_duration_ms"]) for item in items)
            / len(items),
            3,
        ) if items else None,
    }


def _prediction_intervals(alignment_data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    records = alignment_data.get("aligned_records")
    if not isinstance(records, list):
        raise ValueError("Alignment JSON must contain aligned_records")

    predictions: dict[str, dict[str, Any]] = {}
    for record in records:
        line_id = str(record.get("line_id") or "").strip()
        if not line_id:
            continue
        if line_id in predictions:
            raise ValueError(f"Duplicate alignment line_id: {line_id}")

        source_interval = None
        source_start = record.get("source_start", record.get("start"))
        source_end = record.get("source_end", record.get("end"))
        if source_start not in (None, "") and source_end not in (None, ""):
            start = _number(source_start, f"{line_id} source_start")
            end = _number(source_end, f"{line_id} source_end")
            if start < 0 or end <= start:
                raise ValueError(f"{line_id}: invalid source utterance interval")
            source_interval = (start, end)

        words = record.get("words") or []
        if not isinstance(words, list):
            raise ValueError(f"Alignment words for {line_id} must be an array")
        word_intervals = []
        for word_index, word in enumerate(words):
            if not isinstance(word, dict):
                continue
            if word.get("start") in (None, "") or word.get("end") in (None, ""):
                continue
            start = _number(word["start"], f"{line_id} word {word_index} start")
            end = _number(word["end"], f"{line_id} word {word_index} end")
            if start < 0 or end <= start:
                raise ValueError(f"{line_id}: invalid aligned word interval at index {word_index}")
            word_intervals.append((start, end))

        word_envelope = None
        if word_intervals:
            word_envelope = (
                min(start for start, _ in word_intervals),
                max(end for _, end in word_intervals),
            )
        predictions[line_id] = {
            "source_window": source_interval,
            "aligned_word_envelope": word_envelope,
            "aligned_word_count": len(word_intervals),
        }
    return predictions


def evaluate_utterance_timing(
    reference_rows: list[dict[str, Any]], alignment_data: dict[str, Any]
) -> dict[str, Any]:
    """Compare manual utterance spans with both input windows and aligned-word envelopes.

    The aligned-word envelope is the earliest aligned word onset through the latest
    aligned word offset in each utterance. It is not a word-level reference benchmark.
    """
    predictions = _prediction_intervals(alignment_data)
    status_counts = {status: 0 for status in sorted(_ALLOWED)}
    seen_annotation_ids: set[str] = set()
    seen_line_ids: set[str] = set()
    verified: list[dict[str, Any]] = []

    for row_number, row in enumerate(reference_rows, start=2):
        annotation_id = str(row.get("annotation_id") or f"row_{row_number}").strip()
        if annotation_id in seen_annotation_ids:
            raise ValueError(f"Duplicate annotation_id: {annotation_id}")
        seen_annotation_ids.add(annotation_id)

        line_id = str(row.get("line_id") or "").strip()
        if not line_id:
            raise ValueError(f"{annotation_id}: line_id is required")
        if line_id in seen_line_ids:
            raise ValueError(f"Duplicate reference line_id: {line_id}")
        seen_line_ids.add(line_id)

        status = str(row.get("reference_status") or "pending").strip().casefold()
        if status not in _ALLOWED:
            raise ValueError(f"{annotation_id}: invalid reference_status {status!r}")
        status_counts[status] += 1
        if status != "verified":
            continue

        start = _number(row.get("reference_start_seconds"), f"{annotation_id} reference_start_seconds")
        end = _number(row.get("reference_end_seconds"), f"{annotation_id} reference_end_seconds")
        if start < 0 or end <= start:
            raise ValueError(f"{annotation_id}: expected 0 <= reference_start < reference_end")
        verified.append({
            "annotation_id": annotation_id,
            "line_id": line_id,
            "sample_origin": str(row.get("sample_origin") or "unspecified").strip() or "unspecified",
            "reference_start": start,
            "reference_end": end,
        })

    scored_by_predictor: dict[str, list[dict[str, Any]]] = {
        "source_window": [],
        "aligned_word_envelope": [],
    }
    unmatched_by_predictor: dict[str, list[dict[str, Any]]] = {
        "source_window": [],
        "aligned_word_envelope": [],
    }

    for reference in verified:
        line_id = reference["line_id"]
        predicted = predictions.get(line_id)
        for predictor in ("source_window", "aligned_word_envelope"):
            interval = None if predicted is None else predicted[predictor]
            if interval is None:
                unmatched_by_predictor[predictor].append({
                    "annotation_id": reference["annotation_id"],
                    "line_id": line_id,
                    "reason": "prediction_missing" if predicted is None else "interval_missing",
                })
                continue
            predicted_start, predicted_end = interval
            start_error = (predicted_start - reference["reference_start"]) * 1000
            end_error = (predicted_end - reference["reference_end"]) * 1000
            scored_by_predictor[predictor].append({
                **reference,
                "reference_start_seconds": round(reference["reference_start"], 6),
                "reference_end_seconds": round(reference["reference_end"], 6),
                "predicted_start_seconds": round(predicted_start, 6),
                "predicted_end_seconds": round(predicted_end, 6),
                "start_error_ms": round(start_error, 3),
                "end_error_ms": round(end_error, 3),
                "predicted_duration_ms": (predicted_end - predicted_start) * 1000,
                "reference_duration_ms": (reference["reference_end"] - reference["reference_start"]) * 1000,
                "aligned_word_count": 0 if predicted is None else predicted["aligned_word_count"],
            })

    predictor_reports = {}
    for predictor, items in scored_by_predictor.items():
        partitions: dict[str, list[dict[str, Any]]] = {}
        for item in items:
            partitions.setdefault(item["sample_origin"], []).append(item)
        verified_count = len(verified)
        matched_count = len(items)
        predictor_reports[predictor] = {
            "summary": {
                "verified_reference_utterances": verified_count,
                "matched_utterances": matched_count,
                "unmatched_utterances": len(unmatched_by_predictor[predictor]),
                "coverage_percent": round(100 * matched_count / verified_count, 3) if verified_count else None,
            },
            "metrics": {
                "all": _metrics(items),
                "by_sample_origin": {
                    name: _metrics(group) for name, group in sorted(partitions.items())
                },
            },
            "unmatched_utterances": unmatched_by_predictor[predictor],
            "scored_utterances": items,
        }

    has_exclusions = any(status_counts[key] for key in ("pending", "ambiguous", "not_present"))
    return {
        "schema_version": 1,
        "artifact_type": "utterance_timing_evaluation",
        "evaluation_status": (
            "no_verified_rows" if not verified else
            ("reference_has_exclusions" if has_exclusions else "complete_reference")
        ),
        "reference_complete": not has_exclusions,
        "summary": {
            "reference_utterances_total": len(reference_rows),
            "verified_reference_utterances": len(verified),
            "pending_utterances": status_counts["pending"],
            "ambiguous_utterances": status_counts["ambiguous"],
            "not_present_utterances": status_counts["not_present"],
            "status_counts": status_counts,
        },
        "predictors": predictor_reports,
        "alignment_provenance": {
            key: alignment_data.get(key) for key in ("model", "backend", "language", "device", "timing_quality")
        },
        "metric_notes": [
            "Manual intervals are utterance-level references; this report does not score individual word boundaries.",
            "source_window uses the original utterance interval supplied to the aligner.",
            "aligned_word_envelope uses the earliest aligned word start and latest aligned word end in each line.",
            "Boundary errors are predicted minus manual reference; positive values mean late.",
            "Within-tolerance rates count individual boundaries, not whole utterances.",
            "Only reference_status=verified rows enter metrics. Pending, ambiguous and not_present rows remain visible but are excluded.",
            "sample_origin distinguishes representative-only, challenge-only and mixed lines from the original word-level sample design; it is not a statistically balanced utterance sample.",
            "The owner expects small manual boundary uncertainty. Treat a few milliseconds of difference as annotation noise, not a physically exact ground truth.",
            "This is a single-scene engineering diagnostic, not cross-game or cross-language validation.",
        ],
    }


def convert_word_annotations_to_utterances(
    word_rows: list[dict[str, Any]]
) -> list[dict[str, str]]:
    """Collapse repeated word-sample rows into one manual interval per utterance."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for row_number, row in enumerate(word_rows, start=2):
        line_id = str(row.get("line_id") or "").strip()
        if not line_id:
            raise ValueError(f"row {row_number}: line_id is required")
        groups.setdefault(line_id, []).append(row)

    converted = []
    for index, (line_id, rows) in enumerate(sorted(groups.items()), start=1):
        def single_value(field: str) -> str:
            values = {str(row.get(field) or "").strip() for row in rows}
            if len(values) != 1:
                raise ValueError(f"{line_id}: inconsistent {field} values across word rows")
            return next(iter(values))

        manual_start = single_value("reference_start_seconds")
        manual_end = single_value("reference_end_seconds")
        partitions = {str(row.get("sample_partition") or "").strip().casefold() for row in rows}
        if partitions == {"representative"}:
            sample_origin = "representative_only"
        elif partitions == {"challenge"}:
            sample_origin = "challenge_only"
        elif partitions == {"representative", "challenge"}:
            sample_origin = "mixed"
        else:
            sample_origin = "unspecified"

        explicit_statuses = {
            str(row.get("reference_status") or "pending").strip().casefold() for row in rows
        }
        if len(explicit_statuses) != 1:
            raise ValueError(f"{line_id}: inconsistent reference_status values across word rows")
        status = next(iter(explicit_statuses))
        if status == "pending" and all(
            str(row.get("reviewer") or "").strip().casefold() == "verified" for row in rows
        ):
            # The project owner confirmed that 'verified' was entered in reviewer by mistake,
            # while the default 'pending' status was left unchanged in the original sheet.
            status = "verified"

        notes = "Collapsed from " + str(len(rows)) + " word-sample row(s); reference is the whole utterance."
        try:
            start_number = _number(manual_start, f"{line_id} reference_start_seconds")
            end_number = _number(manual_end, f"{line_id} reference_end_seconds")
            if start_number < 0 or end_number <= start_number:
                raise ValueError("invalid interval")
        except ValueError:
            if status == "verified":
                status = "ambiguous"
            notes += " Original interval is non-numeric or invalid and was not auto-corrected."

        reviewer_values = {str(row.get("reviewer") or "").strip() for row in rows}
        reviewer = "project_owner" if reviewer_values == {"verified"} else single_value("reviewer")
        converted.append({
            "annotation_id": f"scene3_UTT{index:03d}",
            "line_id": line_id,
            "sample_origin": sample_origin,
            "source_audio": single_value("source_audio"),
            "transcript_text": single_value("transcript_text"),
            "source_window_start_seconds": single_value("line_start_seconds"),
            "source_window_end_seconds": single_value("line_end_seconds"),
            "reference_start_seconds": manual_start,
            "reference_end_seconds": manual_end,
            "reference_status": status,
            "reviewer": reviewer,
            "source_annotation_ids": ";".join(
                str(row.get("annotation_id") or "").strip() for row in rows
            ),
            "notes": notes,
        })
    return converted
