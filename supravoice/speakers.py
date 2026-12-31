"""Canonical speaker-ID utilities independent of any model or game dataset."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

from .transcripts import TranscriptError

_SPEAKER_ID = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")


def normalize_speaker_label(value: str) -> str:
    """Normalize whitespace and case for exact alias lookup (not fuzzy matching)."""
    return " ".join(str(value).casefold().split())


def load_speaker_catalog(path: str | Path) -> dict[str, Any]:
    catalog_path = Path(path)
    try:
        catalog = json.loads(catalog_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TranscriptError(f"Cannot read speaker catalog {catalog_path}: {exc}") from exc
    if not isinstance(catalog, dict) or catalog.get("schema_version") != 1:
        raise TranscriptError("Speaker catalog must be a JSON object with schema_version=1.")
    if not isinstance(catalog.get("speakers"), list):
        raise TranscriptError("Speaker catalog must contain a 'speakers' array.")
    return catalog


def build_speaker_index(catalog: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """Build a collision-checked index from exact labels to canonical speaker IDs."""
    if catalog.get("schema_version") != 1 or not isinstance(catalog.get("speakers"), list):
        raise TranscriptError("Invalid speaker catalog: expected schema_version=1 and a speakers array.")
    index: dict[str, dict[str, str]] = {}
    ids: set[str] = set()
    for number, speaker in enumerate(catalog["speakers"], start=1):
        if not isinstance(speaker, dict):
            raise TranscriptError(f"Speaker entry #{number} must be an object.")
        speaker_id = speaker.get("speaker_id")
        display_name = speaker.get("display_name")
        aliases = speaker.get("aliases", [])
        if not isinstance(speaker_id, str) or not _SPEAKER_ID.fullmatch(speaker_id):
            raise TranscriptError(f"Invalid canonical speaker_id in entry #{number}: {speaker_id!r}.")
        if speaker_id in ids:
            raise TranscriptError(f"Duplicate canonical speaker_id '{speaker_id}'.")
        ids.add(speaker_id)
        if not isinstance(display_name, str) or not display_name.strip():
            raise TranscriptError(f"Speaker '{speaker_id}' must have a display_name.")
        if not isinstance(aliases, list) or any(not isinstance(alias, str) for alias in aliases):
            raise TranscriptError(f"Speaker '{speaker_id}' aliases must be an array of strings.")
        record = {"speaker_id": speaker_id, "display_name": display_name.strip()}
        for label in [display_name, *aliases]:
            key = normalize_speaker_label(label)
            if not key:
                raise TranscriptError(f"Speaker '{speaker_id}' contains an empty alias.")
            existing = index.get(key)
            if existing and existing["speaker_id"] != speaker_id:
                raise TranscriptError(
                    f"Speaker label {label!r} maps to both '{existing['speaker_id']}' and '{speaker_id}'."
                )
            index[key] = record
    return index


def resolve_speaker_label(label: str | None, catalog: Mapping[str, Any]) -> dict[str, str] | None:
    """Return canonical ID and display name, or None for unknown/unmapped labels."""
    if label is None or not str(label).strip():
        return None
    key = normalize_speaker_label(str(label))
    return build_speaker_index(catalog).get(key)


def add_canonical_speaker_ids(
    rows: list[Mapping[str, Any]],
    catalog: Mapping[str, Any],
    *,
    label_field: str = "character",
) -> list[dict[str, Any]]:
    """Add speaker_id and canonical_display_name without overwriting source labels."""
    index = build_speaker_index(catalog)
    output: list[dict[str, Any]] = []
    for source_row in rows:
        row = dict(source_row)
        label = row.get(label_field)
        match = index.get(normalize_speaker_label(str(label))) if label is not None and str(label).strip() else None
        row["speaker_id"] = match["speaker_id"] if match else ""
        row["canonical_display_name"] = match["display_name"] if match else ""
        row["speaker_identity_status"] = "canonical" if match else "unknown_or_unmapped"
        output.append(row)
    return output
