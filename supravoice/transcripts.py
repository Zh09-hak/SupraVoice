"""Safe, ID-based transcript correction and dialogue-table utilities.

The correction engine intentionally does not use fuzzy text matching. A correction
must target a stable line ID and include the exact source text it expects. This
prevents a correction from silently landing on the wrong line in another scene.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


class TranscriptError(ValueError):
    """Raised when a dialogue table or correction manifest is inconsistent."""


def load_correction_manifest(path: str | Path) -> dict[str, Any]:
    """Load and validate a version-1 JSON correction manifest."""
    manifest_path = Path(path)
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TranscriptError(f"Cannot read correction manifest {manifest_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise TranscriptError("Correction manifest root must be a JSON object.")
    if data.get("schema_version") != 1:
        raise TranscriptError("Unsupported correction manifest schema_version; expected 1.")
    if not isinstance(data.get("corrections"), list):
        raise TranscriptError("Correction manifest must contain a 'corrections' array.")
    return data


def _validate_manifest(
    manifest: Mapping[str, Any],
    *,
    scene_id: str | None = None,
) -> dict[str, dict[str, Any]]:
    if manifest.get("schema_version") != 1:
        raise TranscriptError("Unsupported correction manifest schema_version; expected 1.")
    manifest_scene = manifest.get("scene_id")
    if scene_id and manifest_scene and str(manifest_scene) != scene_id:
        raise TranscriptError(
            f"Correction manifest is for scene '{manifest_scene}', not '{scene_id}'."
        )
    corrections = manifest.get("corrections")
    if not isinstance(corrections, list):
        raise TranscriptError("Correction manifest must contain a 'corrections' array.")

    indexed: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(corrections, start=1):
        if not isinstance(item, dict):
            raise TranscriptError(f"Correction #{index} must be a JSON object.")
        line_id = item.get("line_id")
        expected = item.get("expected_text")
        replacement = item.get("corrected_text")
        status = item.get("status", "approved")
        if not isinstance(line_id, str) or not line_id.strip():
            raise TranscriptError(f"Correction #{index} has no non-empty line_id.")
        if line_id in indexed:
            raise TranscriptError(f"Duplicate correction for line_id '{line_id}'.")
        if not isinstance(expected, str):
            raise TranscriptError(f"Correction '{line_id}' must include expected_text.")
        if not isinstance(replacement, str) or not replacement.strip():
            raise TranscriptError(f"Correction '{line_id}' must include non-empty corrected_text.")
        if status not in {"approved", "pending", "rejected"}:
            raise TranscriptError(f"Correction '{line_id}' has unsupported status '{status}'.")
        indexed[line_id] = item
    return indexed


def apply_corrections(
    rows: Iterable[Mapping[str, Any]],
    manifest: Mapping[str, Any],
    *,
    id_field: str = "line_id",
    text_field: str = "text",
    scene_id: str | None = None,
    strict: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply approved corrections to arbitrary dialogue rows.

    Each correction must reference an existing unique ID and the expected
    original text. If the exact source no longer matches, strict mode raises
    rather than guessing. Re-applying the same manifest is idempotent.

    The output retains source text in `source_text`, stores reviewed text in
    `corrected_text`, and writes the effective text back to `text_field`.
    """
    correction_index = _validate_manifest(manifest, scene_id=scene_id)
    output: list[dict[str, Any]] = []
    row_index: dict[str, int] = {}
    issues: list[str] = []
    counts = {"applied": 0, "already_applied": 0, "pending": 0, "rejected": 0}

    for row_number, source_row in enumerate(rows, start=2):
        row = dict(source_row)
        raw_id = row.get(id_field)
        if raw_id is None or not str(raw_id).strip():
            issues.append(f"Dialogue row {row_number} has an empty '{id_field}'.")
            output.append(row)
            continue
        line_id = str(raw_id).strip()
        if line_id in row_index:
            issues.append(f"Duplicate dialogue line_id '{line_id}' in rows {row_index[line_id]} and {row_number}.")
        else:
            row_index[line_id] = row_number
        if text_field not in row:
            issues.append(f"Dialogue row {row_number} ({line_id}) has no '{text_field}' field.")
            output.append(row)
            continue

        current_text = str(row.get(text_field, ""))
        original_text = str(row.get("source_text") or current_text)
        correction = correction_index.get(line_id)
        if correction is None:
            row.setdefault("source_text", original_text)
            row.setdefault("corrected_text", current_text)
            row.setdefault("correction_status", "not_corrected")
            output.append(row)
            continue

        status = correction.get("status", "approved")
        if status == "pending":
            counts["pending"] += 1
            row.setdefault("source_text", original_text)
            row.setdefault("corrected_text", current_text)
            row["correction_status"] = "pending_review"
            output.append(row)
            continue
        if status == "rejected":
            counts["rejected"] += 1
            row.setdefault("source_text", original_text)
            row.setdefault("corrected_text", current_text)
            row["correction_status"] = "rejected"
            output.append(row)
            continue

        expected = correction["expected_text"]
        replacement = correction["corrected_text"]
        if original_text != expected and current_text != replacement:
            issues.append(
                f"Source-text mismatch for '{line_id}': expected {expected!r}, "
                f"found {original_text!r}. No correction was applied."
            )
            row.setdefault("source_text", original_text)
            row.setdefault("corrected_text", current_text)
            row["correction_status"] = "source_mismatch"
            output.append(row)
            continue

        already_applied = current_text == replacement
        row["source_text"] = original_text if original_text != replacement else expected
        row["corrected_text"] = replacement
        row[text_field] = replacement
        row["correction_status"] = "already_applied" if already_applied else "corrected"
        counts["already_applied" if already_applied else "applied"] += 1
        output.append(row)

    missing_ids = sorted(set(correction_index) - set(row_index))
    if missing_ids:
        issues.append("Correction IDs not found in dialogue table: " + ", ".join(missing_ids))

    summary = {
        "scene_id": manifest.get("scene_id"),
        "corrections_in_manifest": len(correction_index),
        "rows": len(output),
        **counts,
        "issues": issues,
    }
    if strict and issues:
        raise TranscriptError("Correction validation failed:\n- " + "\n- ".join(issues))
    return output, summary


def read_dialogue_csv(path: str | Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a UTF-8 CSV dialogue table while preserving its column order."""
    input_path = Path(path)
    try:
        with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise TranscriptError(f"Dialogue CSV has no header: {input_path}")
            rows = [dict(row) for row in reader]
            return list(reader.fieldnames), rows
    except OSError as exc:
        raise TranscriptError(f"Cannot read dialogue CSV {input_path}: {exc}") from exc


def write_dialogue_csv(
    path: str | Path,
    rows: Iterable[Mapping[str, Any]],
    *,
    fieldnames: list[str] | None = None,
) -> None:
    """Write a UTF-8-BOM CSV atomically, preserving commas and quoted text."""
    output_path = Path(path)
    materialized = [dict(row) for row in rows]
    if fieldnames is None:
        fieldnames = list(materialized[0].keys()) if materialized else []
    for required in ("source_text", "corrected_text", "correction_status"):
        if any(required in row for row in materialized) and required not in fieldnames:
            fieldnames.append(required)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8-sig", newline="", dir=output_path.parent,
            prefix=f".{output_path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary_name = handle.name
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(materialized)
        os.replace(temporary_name, output_path)
    except OSError:
        if temporary_name and os.path.exists(temporary_name):
            os.unlink(temporary_name)
        raise


def apply_corrections_to_csv(
    input_path: str | Path,
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    id_field: str = "line_id",
    text_field: str = "text",
    scene_id: str | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Read, validate, correct and atomically export a dialogue CSV."""
    fieldnames, rows = read_dialogue_csv(input_path)
    manifest = load_correction_manifest(manifest_path)
    corrected_rows, summary = apply_corrections(
        rows, manifest, id_field=id_field, text_field=text_field,
        scene_id=scene_id, strict=strict,
    )
    output_fields = list(fieldnames)
    for new_field in ("source_text", "corrected_text", "correction_status"):
        if new_field not in output_fields:
            output_fields.append(new_field)
    write_dialogue_csv(output_path, corrected_rows, fieldnames=output_fields)
    return summary
