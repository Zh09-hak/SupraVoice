"""Application-level helpers that connect diarization groups to Registry v2.

These functions are intentionally independent of any game, audio filename,
character label, or embedding backend. The caller supplies normalized vectors
and a validated model profile.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .registry import (
    SpeakerRegistryError,
    create_speaker_registry,
    enroll_embedding,
    load_speaker_registry,
    match_embedding,
    save_speaker_registry,
    validate_registry_model,
)


def load_or_create_registry(
    path: str | Path,
    *,
    model_profile: Mapping[str, Any],
) -> dict[str, Any]:
    """Load a compatible Registry v2 or create an empty one at the requested path."""
    registry_path = Path(path)
    if registry_path.is_file():
        registry = load_speaker_registry(registry_path)
        validate_registry_model(registry, model_profile)
        return registry
    return create_speaker_registry(model_profile)


def match_group_embedding(
    registry: Mapping[str, Any] | None,
    embedding: Sequence[float] | np.ndarray,
    *,
    duration_seconds: float,
    model_profile: Mapping[str, Any],
    minimum_group_seconds: float = 4.0,
    similarity_threshold: float | None = None,
    minimum_margin: float = 0.05,
) -> dict[str, Any]:
    """Conservatively resolve one diarization group against a speaker registry.

    Groups below the duration floor are not matched. An empty registry returns
    "not_enrolled". Without a calibrated threshold, candidates may be ranked
    but no canonical speaker ID is assigned.
    """
    try:
        duration = float(duration_seconds)
        minimum = float(minimum_group_seconds)
    except (TypeError, ValueError) as exc:
        raise SpeakerRegistryError("Group duration values must be numeric") from exc
    if not math.isfinite(duration) or duration <= 0:
        raise SpeakerRegistryError("duration_seconds must be finite and positive")
    if not math.isfinite(minimum) or minimum < 0:
        raise SpeakerRegistryError("minimum_group_seconds must be finite and non-negative")

    if duration < minimum:
        return {
            "status": "too_little_speech",
            "speaker_id": None,
            "display_name": None,
            "top_candidate_id": None,
            "top_candidate_name": None,
            "top_score": None,
            "runner_up_score": None,
            "margin": None,
            "candidates": [],
        }

    if registry is None or not registry.get("speakers"):
        return {
            "status": "not_enrolled",
            "speaker_id": None,
            "display_name": None,
            "top_candidate_id": None,
            "top_candidate_name": None,
            "top_score": None,
            "runner_up_score": None,
            "margin": None,
            "candidates": [],
        }

    return match_embedding(
        registry,
        embedding,
        model_profile=model_profile,
        similarity_threshold=similarity_threshold,
        minimum_margin=minimum_margin,
    )


def enroll_group_embedding(
    registry: Mapping[str, Any],
    *,
    speaker_id: str,
    display_name: str,
    embedding: Sequence[float] | np.ndarray,
    duration_seconds: float,
    model_profile: Mapping[str, Any],
    scene_id: str,
    asset_id: str,
    group_id: str,
    aliases: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Enroll a human-approved diarization group and retain its provenance."""
    if not scene_id.strip() or not asset_id.strip() or not group_id.strip():
        raise SpeakerRegistryError("scene_id, asset_id, and group_id must be non-empty")
    for existing_id, record in registry.get("speakers", {}).items():
        for enrollment in record.get("enrollments", []):
            same_source = (
                enrollment.get("scene_id") == scene_id
                and enrollment.get("asset_id") == asset_id
                and enrollment.get("source_group_id") == group_id
            )
            if same_source:
                raise SpeakerRegistryError(
                    f"Group '{group_id}' from scene '{scene_id}' is already enrolled "
                    f"as '{existing_id}'. Do not enroll the same group twice."
                )
    return enroll_embedding(
        registry,
        speaker_id=speaker_id,
        display_name=display_name,
        embedding=embedding,
        duration_seconds=duration_seconds,
        model_profile=model_profile,
        scene_id=scene_id,
        asset_id=asset_id,
        aliases=aliases,
        source_group_id=group_id,
    )


__all__ = [
    "load_or_create_registry",
    "match_group_embedding",
    "enroll_group_embedding",
    "save_speaker_registry",
]
