"""Diagnostic quality checks for WhisperX-style forced-alignment JSON.

This module never edits alignment timestamps. Its thresholds are review heuristics,
not calibrated probabilities or a substitute for listening to the source audio.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _issue(
    code: str,
    message: str,
    *,
    severity: str = "warning",
    **details: Any,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "code": code,
        "severity": severity,
        "message": message,
    }
    result.update(details)
    return result


def analyze_alignment_quality(
    alignment: dict[str, Any],
    *,
    crop_edge_threshold_seconds: float = 0.10,
    low_score_threshold: float = 0.50,
    boundary_edge_context_seconds: float = 0.15,
) -> dict[str, Any]:
    """Analyze alignment records and return a separate, non-destructive QC report.

    A crop-edge warning is raised when the chronologically first or last aligned
    word is within the configured distance of the actual alignment audio window.
    Low word scores are surfaced individually. A separate combined warning
    marks low-scoring first/last words near a crop edge. None of these conditions
    automatically invalidates a whole utterance.
    """
    if not isinstance(alignment, dict):
        raise ValueError("Alignment input must be a JSON object")
    records = alignment.get("aligned_records")
    if not isinstance(records, list):
        raise ValueError("Alignment JSON must contain an 'aligned_records' array")

    edge_threshold = _finite_number(crop_edge_threshold_seconds)
    score_threshold = _finite_number(low_score_threshold)
    boundary_context = _finite_number(boundary_edge_context_seconds)
    if edge_threshold is None or edge_threshold < 0:
        raise ValueError("crop_edge_threshold_seconds must be finite and non-negative")
    if score_threshold is None or not 0.0 <= score_threshold <= 1.0:
        raise ValueError("low_score_threshold must be finite and between 0 and 1")
    if boundary_context is None or boundary_context < 0:
        raise ValueError("boundary_edge_context_seconds must be finite and non-negative")

    status_counts: Counter[str] = Counter()
    warning_counts: Counter[str] = Counter()
    report_records: list[dict[str, Any]] = []
    total_words = 0
    low_score_count = 0
    missing_score_count = 0
    crop_start_count = 0
    crop_end_count = 0
    boundary_low_score_start_count = 0
    boundary_low_score_end_count = 0
    invalid_interval_count = 0
    overlap_record_count = 0
    unaligned_record_count = 0

    for record_index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"aligned_records[{record_index}] must be an object")

        line_id = str(record.get("line_id") or f"record_{record_index + 1}")
        status = str(record.get("status") or "unknown")
        status_counts[status] += 1
        words = record.get("words") or []
        if not isinstance(words, list):
            raise ValueError(f"{line_id}: 'words' must be an array")

        issues: list[dict[str, Any]] = []
        valid_intervals: list[tuple[float, float, int, str]] = []
        low_score_words: list[dict[str, Any]] = []
        total_words += len(words)

        for word_index, word in enumerate(words):
            if not isinstance(word, dict):
                invalid_interval_count += 1
                issues.append(_issue(
                    "INVALID_WORD_RECORD",
                    "Word entry is not a JSON object.",
                    severity="high",
                    word_index=word_index,
                ))
                continue

            word_text = str(word.get("word") or "")
            start = _finite_number(word.get("start"))
            end = _finite_number(word.get("end"))
            if start is None or end is None or end <= start:
                invalid_interval_count += 1
                issues.append(_issue(
                    "INVALID_WORD_INTERVAL",
                    "Word timestamp is missing, non-finite, or has a non-positive duration.",
                    severity="high",
                    word_index=word_index,
                    word=word_text,
                ))
            else:
                valid_intervals.append((start, end, word_index, word_text))

            if "alignment_score" not in word or word.get("alignment_score") is None:
                missing_score_count += 1
                continue

            score = _finite_number(word.get("alignment_score"))
            if score is None:
                issues.append(_issue(
                    "INVALID_ALIGNMENT_SCORE",
                    "Alignment score is not a finite number.",
                    word_index=word_index,
                    word=word_text,
                ))
                continue
            if score < score_threshold:
                low_score_count += 1
                low_score = {
                    "word_index": word_index,
                    "word": word_text,
                    "alignment_score": score,
                }
                if start is not None:
                    low_score["start"] = round(start, 4)
                if end is not None:
                    low_score["end"] = round(end, 4)
                low_score_words.append(low_score)
                issues.append(_issue(
                    "LOW_ALIGNMENT_SCORE",
                    "Word score is below the diagnostic review threshold.",
                    word_index=word_index,
                    word=word_text,
                    alignment_score=score,
                    threshold=score_threshold,
                ))

        window = record.get("alignment_window")
        crop_margins: dict[str, float] | None = None
        boundary_word_scores: dict[str, dict[str, Any]] | None = None
        if window is not None:
            if not isinstance(window, dict):
                issues.append(_issue(
                    "INVALID_ALIGNMENT_WINDOW",
                    "Alignment window is not a JSON object.",
                    severity="high",
                ))
            else:
                window_start = _finite_number(window.get("start"))
                window_end = _finite_number(window.get("end"))
                if window_start is None or window_end is None or window_end <= window_start:
                    issues.append(_issue(
                        "INVALID_ALIGNMENT_WINDOW",
                        "Alignment window boundaries are missing, non-finite, or invalid.",
                        severity="high",
                    ))
                elif valid_intervals:
                    first_interval = min(valid_intervals, key=lambda item: (item[0], item[1], item[2]))
                    last_interval = max(valid_intervals, key=lambda item: (item[1], item[0], -item[2]))
                    first_start = first_interval[0]
                    last_end = last_interval[1]
                    start_margin = first_start - window_start
                    end_margin = window_end - last_end
                    first_word = words[first_interval[2]]
                    last_word = words[last_interval[2]]
                    first_score = _finite_number(first_word.get("alignment_score"))
                    last_score = _finite_number(last_word.get("alignment_score"))
                    boundary_word_scores = {
                        "start": {
                            "word_index": first_interval[2],
                            "word": first_interval[3],
                            "alignment_score": first_score,
                        },
                        "end": {
                            "word_index": last_interval[2],
                            "word": last_interval[3],
                            "alignment_score": last_score,
                        },
                    }
                    crop_margins = {
                        "start": round(start_margin, 4),
                        "end": round(end_margin, 4),
                    }
                    if start_margin <= edge_threshold:
                        crop_start_count += 1
                        detail = "The first aligned word is at or very near the start of the audio crop."
                        if start_margin < 0:
                            detail = "The first aligned word begins before the recorded audio crop boundary."
                        issues.append(_issue(
                            "CROP_EDGE_START",
                            detail,
                            severity="high" if start_margin < 0 else "warning",
                            margin_seconds=round(start_margin, 4),
                            threshold_seconds=edge_threshold,
                        ))
                    if end_margin <= edge_threshold:
                        crop_end_count += 1
                        detail = "The last aligned word is at or very near the end of the audio crop."
                        if end_margin < 0:
                            detail = "The last aligned word ends after the recorded audio crop boundary."
                        issues.append(_issue(
                            "CROP_EDGE_END",
                            detail,
                            severity="high" if end_margin < 0 else "warning",
                            margin_seconds=round(end_margin, 4),
                            threshold_seconds=edge_threshold,
                        ))
                    if (
                        start_margin <= boundary_context
                        and first_score is not None
                        and first_score < score_threshold
                    ):
                        boundary_low_score_start_count += 1
                        issues.append(_issue(
                            "LOW_SCORE_NEAR_CROP_START",
                            "The first aligned word is near the crop start and has a low alignment score.",
                            word_index=first_interval[2],
                            word=first_interval[3],
                            alignment_score=first_score,
                            margin_seconds=round(start_margin, 4),
                            context_threshold_seconds=boundary_context,
                            score_threshold=score_threshold,
                        ))
                    if (
                        end_margin <= boundary_context
                        and last_score is not None
                        and last_score < score_threshold
                    ):
                        boundary_low_score_end_count += 1
                        issues.append(_issue(
                            "LOW_SCORE_NEAR_CROP_END",
                            "The last aligned word is near the crop end and has a low alignment score.",
                            word_index=last_interval[2],
                            word=last_interval[3],
                            alignment_score=last_score,
                            margin_seconds=round(end_margin, 4),
                            context_threshold_seconds=boundary_context,
                            score_threshold=score_threshold,
                        ))
        elif valid_intervals:
            issues.append(_issue(
                "MISSING_ALIGNMENT_WINDOW",
                "Cannot evaluate crop-edge distance because alignment_window is absent.",
            ))

        unaligned_words = record.get("unaligned_words") or []
        if not isinstance(unaligned_words, list):
            unaligned_words = [str(unaligned_words)]
        if unaligned_words:
            unaligned_record_count += 1
            issues.append(_issue(
                "UNALIGNED_WORDS",
                "Some transcript tokens did not receive timestamps.",
                severity="high",
                unaligned_words=[str(item) for item in unaligned_words],
            ))
        if status == "aligned" and not words:
            issues.append(_issue(
                "ALIGNED_WITHOUT_WORDS",
                "Record status is aligned but no word timestamps were returned.",
                severity="high",
            ))

        overlap_detected = bool(record.get("word_overlap_detected"))
        if overlap_detected:
            overlap_record_count += 1
            issues.append(_issue(
                "CROSS_UTTERANCE_WORD_OVERLAP",
                "Record participates in a cross-utterance word-overlap candidate.",
            ))

        for item in issues:
            warning_counts[item["code"]] += 1

        report_records.append({
            "line_id": line_id,
            "status": status,
            "word_count": len(words),
            "valid_word_interval_count": len(valid_intervals),
            "crop_edge_margins_seconds": crop_margins,
            "boundary_word_scores": boundary_word_scores,
            "low_score_words": low_score_words,
            "unaligned_words": [str(item) for item in unaligned_words],
            "word_overlap_detected": overlap_detected,
            "warnings": issues,
        })

    records_with_warnings = sum(1 for item in report_records if item["warnings"])
    warning_count = sum(warning_counts.values())
    source_audio = alignment.get("audio") or {}
    source_input = alignment.get("input") or {}
    if not isinstance(source_audio, dict):
        source_audio = {}
    if not isinstance(source_input, dict):
        source_input = {}

    return {
        "schema_version": 1,
        "report_type": "alignment_quality_control",
        "source": {
            "backend": alignment.get("backend"),
            "model": alignment.get("model"),
            "language": alignment.get("language"),
            "device": alignment.get("device"),
            "audio_file": source_audio.get("source_file"),
            "manifest_file": source_input.get("manifest_file"),
            "padding_seconds": source_input.get("padding_seconds"),
        },
        "thresholds": {
            "crop_edge_seconds": edge_threshold,
            "low_alignment_score": score_threshold,
            "boundary_edge_context_seconds": boundary_context,
        },
        "summary": {
            "records_total": len(records),
            "status_counts": dict(sorted(status_counts.items())),
            "words_total": total_words,
            "low_score_word_count": low_score_count,
            "words_without_score_count": missing_score_count,
            "crop_edge_start_record_count": crop_start_count,
            "crop_edge_end_record_count": crop_end_count,
            "low_score_near_crop_start_record_count": boundary_low_score_start_count,
            "low_score_near_crop_end_record_count": boundary_low_score_end_count,
            "invalid_word_interval_count": invalid_interval_count,
            "records_with_unaligned_words": unaligned_record_count,
            "records_with_word_overlap_flag": overlap_record_count,
            "records_with_warnings": records_with_warnings,
            "warning_count": warning_count,
            "warnings_by_code": dict(sorted(warning_counts.items())),
        },
        "records": report_records,
        "limitations": [
            "Alignment scores are model diagnostics, not calibrated probabilities.",
            "An aligned status means timestamps were returned; it does not prove that the transcript was aligned to the correct occurrence in the audio.",
            "Warnings are review cues only. This report never changes timestamps or source annotations.",
            "A clean QC report does not replace listening review or independent timing evaluation.",
        ],
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a compact human-readable companion report."""
    source = report.get("source") or {}
    thresholds = report.get("thresholds") or {}
    summary = report.get("summary") or {}
    lines = [
        "# Alignment Quality Control",
        "",
        f"- Audio: {source.get('audio_file') or 'unknown'}",
        f"- Model: {source.get('model') or 'unknown'}",
        f"- Language/device: {source.get('language') or 'unknown'} / {source.get('device') or 'unknown'}",
        f"- Manifest: {source.get('manifest_file') or 'unknown'}",
        f"- Crop-edge threshold: {thresholds.get('crop_edge_seconds')} s",
        f"- Low-score threshold: {thresholds.get('low_alignment_score')}",
        f"- Boundary-word context: {thresholds.get('boundary_edge_context_seconds')} s",
        "",
        "## Summary",
        "",
        "| Metric | Count |",
        "|---|---:|",
        f"| Records | {summary.get('records_total', 0)} |",
        f"| Words | {summary.get('words_total', 0)} |",
        f"| Low-score words | {summary.get('low_score_word_count', 0)} |",
        f"| Records near crop start | {summary.get('crop_edge_start_record_count', 0)} |",
        f"| Records near crop end | {summary.get('crop_edge_end_record_count', 0)} |",
        f"| Low-score boundary words near crop start | {summary.get('low_score_near_crop_start_record_count', 0)} |",
        f"| Low-score boundary words near crop end | {summary.get('low_score_near_crop_end_record_count', 0)} |",
        f"| Records with warnings | {summary.get('records_with_warnings', 0)} |",
        f"| Total warnings | {summary.get('warning_count', 0)} |",
        "",
        "## Records requiring review",
        "",
    ]

    flagged = [item for item in report.get("records", []) if item.get("warnings")]
    if not flagged:
        lines.append("No QC warnings were produced at the configured thresholds.")
    else:
        for item in flagged:
            margins = item.get("crop_edge_margins_seconds")
            margin_text = (
                f"start={margins.get('start')} s, end={margins.get('end')} s"
                if isinstance(margins, dict) else "unavailable"
            )
            lines.extend([
                f"### {item.get('line_id')} — {item.get('status')}",
                "",
                f"- Words: {item.get('word_count')}; crop margins: {margin_text}",
            ])
            for warning in item.get("warnings", []):
                word_label = ""
                if "word" in warning:
                    word_label = f" ({warning.get('word')!r}, index {warning.get('word_index')})"
                extra = ""
                if "alignment_score" in warning:
                    extra = f"; score={warning.get('alignment_score')}"
                if "margin_seconds" in warning:
                    extra = f"; margin={warning.get('margin_seconds')} s"
                lines.append(
                    f"- **{warning.get('code')}**{word_label}: {warning.get('message')}{extra}"
                )
            lines.append("")

    lines.extend([
        "## Interpretation",
        "",
        "This is a diagnostic report, not an automatic acceptance/rejection decision. "
        "Alignment scores are not calibrated probabilities, and no timestamps were modified.",
        "",
    ])
    return "\n".join(lines)
