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

    # Durations are accumulated from floating-point audio intervals. Treat
    # sub-microsecond differences at the configured floor as representation
    # noise, not as real missing speech.
    if duration < minimum and not math.isclose(duration, minimum, rel_tol=0.0, abs_tol=1e-6):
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


def combine_group_embeddings(
    groups: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Combine manually confirmed groups into one normalized speaker sample.

    Each item needs a unique group_id, an embedding vector, and speech duration.
    Embeddings are normalized individually and weighted by the amount of speech.
    """
    if not groups:
        raise SpeakerRegistryError("At least one diarization group is required")

    group_ids: list[str] = []
    weighted_sum: np.ndarray | None = None
    total_duration = 0.0
    dimension: int | None = None

    for index, group in enumerate(groups, start=1):
        group_id = group.get("group_id")
        if not isinstance(group_id, str) or not group_id.strip() or "+" in group_id:
            raise SpeakerRegistryError(
                f"Invalid group_id in combined sample #{index}; IDs must be non-empty and cannot contain '+'"
            )
        group_id = group_id.strip()
        if group_id in group_ids:
            raise SpeakerRegistryError(f"Duplicate group_id in combined sample: {group_id}")

        try:
            duration = float(group.get("duration_seconds"))
        except (TypeError, ValueError) as exc:
            raise SpeakerRegistryError(f"Invalid duration for group '{group_id}'") from exc
        if not math.isfinite(duration) or duration <= 0:
            raise SpeakerRegistryError(f"Duration for group '{group_id}' must be finite and positive")

        try:
            vector = np.asarray(group.get("embedding"), dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise SpeakerRegistryError(f"Invalid embedding for group '{group_id}'") from exc
        if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
            raise SpeakerRegistryError(f"Embedding for group '{group_id}' must be a finite non-empty vector")
        if dimension is None:
            dimension = int(vector.size)
        elif vector.size != dimension:
            raise SpeakerRegistryError("Cannot combine speaker groups with different embedding dimensions")

        norm = float(np.linalg.norm(vector))
        if not math.isfinite(norm) or norm <= 1e-12:
            raise SpeakerRegistryError(f"Embedding for group '{group_id}' has a zero or invalid norm")
        normalized = vector / norm
        weighted_sum = normalized * duration if weighted_sum is None else weighted_sum + normalized * duration
        total_duration += duration
        group_ids.append(group_id)

    if weighted_sum is None or not math.isfinite(total_duration) or total_duration <= 0:
        raise SpeakerRegistryError("Combined group sample has invalid total duration")
    combined_norm = float(np.linalg.norm(weighted_sum))
    if not math.isfinite(combined_norm) or combined_norm <= 1e-12:
        raise SpeakerRegistryError("Combined group embeddings cancel to a zero vector")

    return {
        "group_id": "+".join(group_ids),
        "duration_seconds": total_duration,
        "embedding": (weighted_sum / combined_norm).tolist(),
    }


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
    """Enroll a human-approved group combination and retain its provenance."""
    if not scene_id.strip() or not asset_id.strip() or not group_id.strip():
        raise SpeakerRegistryError("scene_id, asset_id, and group_id must be non-empty")

    requested_groups = [part.strip() for part in group_id.split("+")]
    if any(not part for part in requested_groups) or len(set(requested_groups)) != len(requested_groups):
        raise SpeakerRegistryError("group_id contains blank or duplicate component IDs")
    requested_set = set(requested_groups)

    for existing_id, record in registry.get("speakers", {}).items():
        for enrollment in record.get("enrollments", []):
            same_source = (
                enrollment.get("scene_id") == scene_id
                and enrollment.get("asset_id") == asset_id
            )
            if not same_source:
                continue
            existing_source_id = str(enrollment.get("source_group_id") or "")
            existing_groups = {part.strip() for part in existing_source_id.split("+") if part.strip()}
            overlap = requested_set.intersection(existing_groups)
            if overlap:
                overlap_list = ", ".join(sorted(overlap))
                raise SpeakerRegistryError(
                    f"Group component(s) {overlap_list} from scene '{scene_id}' are already enrolled "
                    f"as '{existing_id}'. Do not enroll a source group twice."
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
    "combine_group_embeddings",
    "enroll_group_embedding",
    "save_speaker_registry",
]
