"""Independent word-boundary evaluation against manually annotated intervals."""
from __future__ import annotations
import math
import re
from typing import Any

_ALLOWED = {"pending", "verified", "ambiguous", "not_present"}
_TOLERANCES = (50.0, 100.0, 200.0)

def normalize_word_token(value: Any) -> str:
    text = str(value or "").casefold().replace("’", "'").strip()
    return re.sub(r"^[^\w']+|[^\w']+$", "", text, flags=re.UNICODE)

def _number(value: Any, label: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be numeric") from exc
    if not math.isfinite(out):
        raise ValueError(f"{label} must be finite")
    return out

def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * p
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] if lo == hi else ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo)

def _summary(errors: list[float]) -> dict[str, Any]:
    absolute = [abs(x) for x in errors]
    if not errors:
        return {
            "count": 0, "mae_ms": None, "median_absolute_error_ms": None,
            "p90_absolute_error_ms": None, "max_absolute_error_ms": None,
            "signed_bias_ms": None,
            "within_tolerance": {
                f"{int(t)}_ms": {"count": 0, "percent": None} for t in _TOLERANCES
            },
        }
    return {
        "count": len(errors),
        "mae_ms": round(sum(absolute) / len(absolute), 3),
        "median_absolute_error_ms": round(_percentile(absolute, .5), 3),
        "p90_absolute_error_ms": round(_percentile(absolute, .9), 3),
        "max_absolute_error_ms": round(max(absolute), 3),
        "signed_bias_ms": round(sum(errors) / len(errors), 3),
        "within_tolerance": {
            f"{int(t)}_ms": {
                "count": sum(v <= t for v in absolute),
                "percent": round(100 * sum(v <= t for v in absolute) / len(absolute), 3),
            } for t in _TOLERANCES
        },
    }

def _metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
    starts = [x["start_error_ms"] for x in items]
    ends = [x["end_error_ms"] for x in items]
    return {
        "word_count": len(items),
        "start_boundary": _summary(starts),
        "end_boundary": _summary(ends),
        "all_boundaries": _summary(starts + ends),
        "duration_mae_ms": round(
            sum(abs(x["predicted_duration_ms"] - x["reference_duration_ms"]) for x in items) / len(items), 3
        ) if items else None,
    }

def evaluate_word_timing(reference_rows: list[dict[str, Any]], alignment_data: dict[str, Any]) -> dict[str, Any]:
    """Score verified manual intervals; pending and ambiguous rows remain visible."""
    records = alignment_data.get("aligned_records")
    if not isinstance(records, list):
        raise ValueError("Alignment JSON must contain aligned_records")
    predictions: dict[tuple[str, int], dict[str, Any]] = {}
    seen_lines: set[str] = set()
    for record in records:
        line = str(record.get("line_id") or "").strip()
        if not line:
            continue
        if line in seen_lines:
            raise ValueError(f"Duplicate alignment line_id: {line}")
        seen_lines.add(line)
        words = record.get("words") or []
        if not isinstance(words, list):
            raise ValueError(f"Alignment words for {line} must be an array")
        for index, word in enumerate(words):
            if isinstance(word, dict):
                predictions[(line, index)] = word

    status_counts = {key: 0 for key in sorted(_ALLOWED)}
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, int]] = set()
    verified = []
    for rowno, row in enumerate(reference_rows, start=2):
        aid = str(row.get("annotation_id") or f"row_{rowno}").strip()
        if aid in seen_ids:
            raise ValueError(f"Duplicate annotation_id: {aid}")
        seen_ids.add(aid)
        status = str(row.get("reference_status") or "pending").strip().casefold()
        if status not in _ALLOWED:
            raise ValueError(f"{aid}: invalid reference_status {status!r}")
        status_counts[status] += 1
        if status != "verified":
            continue
        line = str(row.get("line_id") or "").strip()
        if not line:
            raise ValueError(f"{aid}: line_id is required")
        try:
            index = int(row.get("word_index"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{aid}: word_index must be an integer") from exc
        if index < 0:
            raise ValueError(f"{aid}: word_index cannot be negative")
        key = (line, index)
        if key in seen_keys:
            raise ValueError(f"Duplicate verified reference word: {line}/{index}")
        seen_keys.add(key)
        token = str(row.get("token") or "").strip()
        if not normalize_word_token(token):
            raise ValueError(f"{aid}: token is required")
        start = _number(row.get("reference_start_seconds"), f"{aid} reference_start_seconds")
        end = _number(row.get("reference_end_seconds"), f"{aid} reference_end_seconds")
        if start < 0 or end <= start:
            raise ValueError(f"{aid}: expected 0 <= reference_start < reference_end")
        verified.append({
            "annotation_id": aid,
            "sample_partition": str(row.get("sample_partition") or "unspecified").strip() or "unspecified",
            "line_id": line, "word_index": index, "token": token,
            "reference_start": start, "reference_end": end,
        })

    scored = []
    unmatched = []
    for ref in verified:
        pred = predictions.get((ref["line_id"], ref["word_index"]))
        reason = None
        if pred is None:
            reason = "prediction_missing"
        elif normalize_word_token(pred.get("word")) != normalize_word_token(ref["token"]):
            reason = "token_mismatch"
        if reason:
            unmatched.append({
                "annotation_id": ref["annotation_id"], "line_id": ref["line_id"],
                "word_index": ref["word_index"], "token": ref["token"],
                "reason": reason, "predicted_token": None if pred is None else pred.get("word"),
            })
            continue
        ps = _number(pred.get("start"), f"{ref['annotation_id']} predicted start")
        pe = _number(pred.get("end"), f"{ref['annotation_id']} predicted end")
        if ps < 0 or pe <= ps:
            unmatched.append({
                "annotation_id": ref["annotation_id"], "line_id": ref["line_id"],
                "word_index": ref["word_index"], "token": ref["token"],
                "reason": "invalid_prediction_interval", "predicted_token": pred.get("word"),
            })
            continue
        se = (ps - ref["reference_start"]) * 1000
        ee = (pe - ref["reference_end"]) * 1000
        scored.append({
            **ref,
            "reference_start_seconds": round(ref["reference_start"], 6),
            "reference_end_seconds": round(ref["reference_end"], 6),
            "predicted_start_seconds": round(ps, 6),
            "predicted_end_seconds": round(pe, 6),
            "predicted_token": pred.get("word"),
            "alignment_score": pred.get("alignment_score"),
            "start_error_ms": round(se, 3),
            "end_error_ms": round(ee, 3),
            "predicted_duration_ms": (pe - ps) * 1000,
            "reference_duration_ms": (ref["reference_end"] - ref["reference_start"]) * 1000,
        })

    partitions: dict[str, list[dict[str, Any]]] = {}
    for item in scored:
        partitions.setdefault(item["sample_partition"], []).append(item)
    verified_count, matched = len(verified), len(scored)
    return {
        "schema_version": 1,
        "artifact_type": "word_timing_evaluation",
        "evaluation_status": "no_verified_rows" if not verified_count else ("incomplete_reference" if status_counts["pending"] else "complete_reference"),
        "reference_complete": status_counts["pending"] == 0,
        "summary": {
            "reference_rows_total": len(reference_rows),
            "verified_reference_words": verified_count,
            "pending_words": status_counts["pending"],
            "ambiguous_words": status_counts["ambiguous"],
            "not_present_words": status_counts["not_present"],
            "matched_words": matched,
            "missing_or_mismatched_predictions": len(unmatched),
            "alignment_word_coverage_percent": round(100 * matched / verified_count, 3) if verified_count else None,
            "status_counts": status_counts,
        },
        "metrics": {
            "all": _metrics(scored),
            "by_partition": {name: _metrics(items) for name, items in sorted(partitions.items())},
        },
        "unmatched_words": unmatched,
        "scored_words": scored,
        "metric_notes": [
            "Errors are predicted boundary minus manual boundary; MAE and percentiles use absolute error.",
            "Within-tolerance rates count individual boundaries, not whole words.",
            "Only reference_status=verified rows enter timing metrics; other statuses remain visible in summary.",
            "Predictions are matched by line_id and zero-based word_index, then normalized token text is checked.",
            "Overlapping reference intervals are valid and are never clipped or de-overlapped.",
            "Alignment scores are diagnostic metadata, not probabilities or timing-error estimates.",
            "Scene 3 is an in-scene engineering diagnostic, not a held-out cross-game benchmark.",
        ],
    }
