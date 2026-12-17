"""Versioned, model-aware speaker registry with conservative unknown handling."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


class SpeakerRegistryError(ValueError):
    """Invalid registry, embedding, or incompatible model profile."""


_ID = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
_MODEL_KEYS = (
    "backend", "model_id", "revision", "embedding_dimension",
    "sample_rate_hz", "normalization", "preprocessing_profile_id",
)


def validate_model_profile(profile: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(profile, Mapping):
        raise SpeakerRegistryError("model_profile must be an object")
    result = dict(profile)
    for key in ("backend", "model_id", "normalization", "preprocessing_profile_id"):
        value = result.get(key)
        if not isinstance(value, str) or not value.strip():
            raise SpeakerRegistryError(f"model_profile.{key} must be a non-empty string")
        result[key] = value.strip()
    if result.get("revision") is not None and not isinstance(result["revision"], str):
        raise SpeakerRegistryError("model_profile.revision must be a string or null")
    for key in ("embedding_dimension", "sample_rate_hz"):
        value = result.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise SpeakerRegistryError(f"model_profile.{key} must be a positive integer")
    if result["normalization"] != "l2":
        raise SpeakerRegistryError("registry v2 requires L2-normalized embeddings")
    return {key: result.get(key) for key in _MODEL_KEYS}


def _vector(value: Sequence[float] | np.ndarray, dimension: int) -> np.ndarray:
    try:
        vector = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise SpeakerRegistryError("embedding must be a numeric vector") from exc
    if len(vector) != dimension:
        raise SpeakerRegistryError(
            f"Embedding dimension mismatch: expected {dimension}, received {len(vector)}"
        )
    if not np.isfinite(vector).all():
        raise SpeakerRegistryError("embedding contains NaN or infinite values")
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise SpeakerRegistryError("embedding is a zero vector")
    return vector / norm


def create_speaker_registry(model_profile: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "model": validate_model_profile(model_profile),
        "speakers": {},
    }


def _validate_registry(registry: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(registry, Mapping) or registry.get("schema_version") != 2:
        raise SpeakerRegistryError("Speaker registry must use schema_version=2")
    model = validate_model_profile(registry.get("model", {}))
    speakers = registry.get("speakers")
    if not isinstance(speakers, Mapping):
        raise SpeakerRegistryError("Speaker registry must contain a speakers object")

    validated = {}
    for speaker_id, record in speakers.items():
        if not isinstance(speaker_id, str) or not _ID.fullmatch(speaker_id):
            raise SpeakerRegistryError(f"Invalid canonical speaker_id: {speaker_id!r}")
        if not isinstance(record, Mapping):
            raise SpeakerRegistryError(f"Speaker record '{speaker_id}' must be an object")
        name = record.get("display_name")
        if not isinstance(name, str) or not name.strip():
            raise SpeakerRegistryError(f"Speaker '{speaker_id}' needs a display_name")
        centroid = _vector(record.get("centroid", []), model["embedding_dimension"])
        weighted_sum = np.asarray(record.get("weighted_embedding_sum", []), dtype=np.float64).reshape(-1)
        if len(weighted_sum) != model["embedding_dimension"] or not np.isfinite(weighted_sum).all():
            raise SpeakerRegistryError(f"Speaker '{speaker_id}' weighted_embedding_sum has an invalid dimension or value")
        if np.linalg.norm(weighted_sum) <= 1e-12:
            raise SpeakerRegistryError(f"Speaker '{speaker_id}' weighted_embedding_sum is a zero vector")
        if not np.allclose(weighted_sum / np.linalg.norm(weighted_sum), centroid, atol=1e-5):
            raise SpeakerRegistryError(f"Speaker '{speaker_id}' centroid does not match weighted_embedding_sum")
        try:
            seconds = float(record.get("enrolled_seconds", 0))
        except (TypeError, ValueError) as exc:
            raise SpeakerRegistryError("enrolled_seconds must be numeric") from exc
        count = record.get("sample_count")
        if not math.isfinite(seconds) or seconds <= 0:
            raise SpeakerRegistryError(f"Speaker '{speaker_id}' enrolled_seconds must be positive")
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise SpeakerRegistryError(f"Speaker '{speaker_id}' sample_count must be positive")
        aliases = record.get("aliases", [])
        scenes = record.get("scenes", [])
        enrollments = record.get("enrollments", [])
        if not isinstance(aliases, list) or any(not isinstance(x, str) for x in aliases):
            raise SpeakerRegistryError(f"Speaker '{speaker_id}' aliases must be strings")
        if not isinstance(scenes, list) or any(not isinstance(x, str) for x in scenes):
            raise SpeakerRegistryError(f"Speaker '{speaker_id}' scenes must be strings")
        if not isinstance(enrollments, list) or any(not isinstance(x, Mapping) for x in enrollments):
            raise SpeakerRegistryError(f"Speaker '{speaker_id}' enrollments must be objects")
        validated[speaker_id] = {
            "display_name": name.strip(),
            "aliases": list(aliases),
            "centroid": centroid.tolist(),
            "weighted_embedding_sum": weighted_sum.tolist(),
            "enrolled_seconds": seconds,
            "sample_count": count,
            "scenes": list(scenes),
            "enrollments": [dict(x) for x in enrollments],
        }
    return {"schema_version": 2, "model": model, "speakers": validated}


def validate_registry_model(
    registry: Mapping[str, Any],
    model_profile: Mapping[str, Any],
) -> None:
    stored = _validate_registry(registry)["model"]
    requested = validate_model_profile(model_profile)
    incompatible = [key for key in _MODEL_KEYS if stored.get(key) != requested.get(key)]
    if incompatible:
        raise SpeakerRegistryError(
            "Embedding model profile is incompatible with registry: " + ", ".join(incompatible)
        )


def enroll_embedding(
    registry: Mapping[str, Any],
    *,
    speaker_id: str,
    display_name: str,
    embedding: Sequence[float] | np.ndarray,
    duration_seconds: float,
    model_profile: Mapping[str, Any],
    scene_id: str | None = None,
    asset_id: str | None = None,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
    aliases: Sequence[str] | None = None,
    source_group_id: str | None = None,
) -> dict[str, Any]:
    """Enroll one human-approved sample and update a duration-weighted centroid."""
    if not isinstance(speaker_id, str) or not _ID.fullmatch(speaker_id):
        raise SpeakerRegistryError(f"Invalid canonical speaker_id: {speaker_id!r}")
    if not isinstance(display_name, str) or not display_name.strip():
        raise SpeakerRegistryError("display_name must be a non-empty string")
    try:
        duration = float(duration_seconds)
    except (TypeError, ValueError) as exc:
        raise SpeakerRegistryError("duration_seconds must be numeric") from exc
    if not math.isfinite(duration) or duration <= 0:
        raise SpeakerRegistryError("duration_seconds must be finite and positive")

    output = _validate_registry(registry)
    profile = validate_model_profile(model_profile)
    validate_registry_model(output, profile)
    vector = _vector(embedding, profile["embedding_dimension"])

    if start_seconds is not None:
        start_seconds = float(start_seconds)
        if not math.isfinite(start_seconds) or start_seconds < 0:
            raise SpeakerRegistryError("start_seconds must be finite and non-negative")
    if end_seconds is not None:
        end_seconds = float(end_seconds)
        if not math.isfinite(end_seconds) or end_seconds <= 0:
            raise SpeakerRegistryError("end_seconds must be finite and positive")
    if start_seconds is not None and end_seconds is not None:
        if end_seconds <= start_seconds:
            raise SpeakerRegistryError("end_seconds must be greater than start_seconds")
        if not math.isclose(end_seconds - start_seconds, duration, rel_tol=0.02, abs_tol=0.1):
            raise SpeakerRegistryError("duration_seconds does not agree with the enrollment time interval")

    alias_values = list(aliases or [])
    if any(not isinstance(alias, str) or not alias.strip() for alias in alias_values):
        raise SpeakerRegistryError("aliases must contain non-empty strings")

    record = output["speakers"].get(speaker_id)
    if record is None:
        record = {
            "display_name": display_name.strip(),
            "aliases": [],
            "centroid": vector.tolist(),
            "weighted_embedding_sum": (vector * duration).tolist(),
            "enrolled_seconds": duration,
            "sample_count": 1,
            "scenes": [],
            "enrollments": [],
        }
        output["speakers"][speaker_id] = record
    else:
        if record["display_name"].casefold() != display_name.strip().casefold():
            raise SpeakerRegistryError(f"Display name mismatch for '{speaker_id}'")
        previous_seconds = float(record["enrolled_seconds"])
        weighted = np.asarray(record["weighted_embedding_sum"], dtype=np.float64) + vector * duration
        norm = float(np.linalg.norm(weighted))
        if norm <= 1e-12:
            raise SpeakerRegistryError("Enrollment would collapse the speaker centroid")
        record["weighted_embedding_sum"] = weighted.tolist()
        record["centroid"] = (weighted / norm).tolist()
        record["enrolled_seconds"] = previous_seconds + duration
        record["sample_count"] += 1

    for alias in alias_values:
        if alias not in record["aliases"]:
            record["aliases"].append(alias)
    if scene_id and scene_id not in record["scenes"]:
        record["scenes"].append(scene_id)
    record["enrollments"].append({
        "scene_id": scene_id,
        "asset_id": asset_id,
        "start_seconds": start_seconds,
        "end_seconds": end_seconds,
        "duration_seconds": duration,
        "source_group_id": source_group_id,
    })
    return output


def match_embedding(
    registry: Mapping[str, Any],
    embedding: Sequence[float] | np.ndarray,
    *,
    model_profile: Mapping[str, Any],
    similarity_threshold: float | None = None,
    minimum_margin: float = 0.05,
) -> dict[str, Any]:
    """Rank candidates; assign an identity only with a calibrated threshold and margin."""
    valid = _validate_registry(registry)
    profile = validate_model_profile(model_profile)
    validate_registry_model(valid, profile)
    query = _vector(embedding, profile["embedding_dimension"])
    margin_limit = float(minimum_margin)
    if not math.isfinite(margin_limit) or not 0 <= margin_limit <= 2:
        raise SpeakerRegistryError("minimum_margin must be finite and between 0 and 2")
    threshold = None if similarity_threshold is None else float(similarity_threshold)
    if threshold is not None and (not math.isfinite(threshold) or not -1 <= threshold <= 1):
        raise SpeakerRegistryError("similarity_threshold must be between -1 and 1")

    candidates = []
    for candidate_id, record in valid["speakers"].items():
        centroid = np.asarray(record["centroid"], dtype=np.float64)
        candidates.append({
            "speaker_id": candidate_id,
            "display_name": record["display_name"],
            "similarity": float(np.clip(query @ centroid, -1.0, 1.0)),
        })
    candidates.sort(key=lambda x: x["similarity"], reverse=True)
    if not candidates:
        return {
            "status": "unknown", "speaker_id": None, "display_name": None,
            "top_score": None, "runner_up_score": None, "margin": None, "candidates": [],
        }

    best = candidates[0]
    runner_up = candidates[1]["similarity"] if len(candidates) > 1 else None
    margin = best["similarity"] - runner_up if runner_up is not None else 2.0
    if threshold is None:
        status, assigned = "uncalibrated", None
    elif best["similarity"] < threshold:
        status, assigned = "unknown", None
    elif margin < margin_limit:
        status, assigned = "ambiguous", None
    else:
        status, assigned = "matched", best["speaker_id"]
    return {
        "status": status,
        "speaker_id": assigned,
        "display_name": best["display_name"] if assigned else None,
        "top_candidate_id": best["speaker_id"],
        "top_candidate_name": best["display_name"],
        "top_score": best["similarity"],
        "runner_up_score": runner_up,
        "margin": margin,
        "candidates": candidates,
    }


def load_speaker_registry(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SpeakerRegistryError(f"Cannot read speaker registry {source}: {exc}") from exc
    return _validate_registry(data)


def save_speaker_registry(registry: Mapping[str, Any], path: str | Path) -> None:
    """Atomically save a validated registry as UTF-8 JSON."""
    valid = _validate_registry(registry)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=destination.parent,
            prefix=f".{destination.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary = handle.name
            json.dump(valid, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, destination)
    except OSError:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
        raise



def model_profile_from_project_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Build registry model metadata from the validated project profile data."""
    embedding = config.get("speaker_embedding")
    if not isinstance(embedding, Mapping):
        raise SpeakerRegistryError("project config needs a speaker_embedding object")
    return validate_model_profile({
        "backend": embedding.get("backend"),
        "model_id": embedding.get("model_id"),
        "revision": embedding.get("revision"),
        "embedding_dimension": embedding.get("dimension"),
        "sample_rate_hz": embedding.get("sample_rate_hz"),
        "normalization": embedding.get("normalization", "l2"),
        "preprocessing_profile_id": embedding.get("preprocessing_profile_id"),
    })
