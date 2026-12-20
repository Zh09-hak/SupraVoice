"""Project profile loading and validation.

A project profile contains source-specific settings. Core code should consume
this object instead of embedding filenames, languages, channels or thresholds.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


class ProjectConfigError(ValueError):
    """Raised when a project profile is missing or contains invalid settings."""


_PROJECT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_LANGUAGE_TAG = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$")


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ProjectConfigError(f"'{name}' must be a JSON object")
    return value


def _positive_number(value: Any, name: str, *, allow_zero: bool = False) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ProjectConfigError(f"'{name}' must be numeric") from exc
    invalid = number < 0 if allow_zero else number <= 0
    if invalid:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ProjectConfigError(f"'{name}' must be {qualifier}")
    return number


def validate_project_config(data: Mapping[str, Any]) -> dict[str, Any]:
    """Validate project profile schema version 1 and return a plain dict."""
    if not isinstance(data, dict):
        raise ProjectConfigError("Project profile root must be a JSON object")
    if data.get("schema_version") != 1:
        raise ProjectConfigError("Unsupported project profile schema_version; expected 1")

    project_id = data.get("project_id")
    if not isinstance(project_id, str) or not _PROJECT_ID.fullmatch(project_id):
        raise ProjectConfigError("'project_id' must be a stable identifier using letters, digits, '.', '_' or '-'")

    languages = _mapping(data.get("languages"), "languages")
    for key in ("source", "target"):
        language = languages.get(key)
        if not isinstance(language, str) or not _LANGUAGE_TAG.fullmatch(language):
            raise ProjectConfigError(f"'languages.{key}' must be a valid language tag such as 'en' or 'ru-RU'")

    media = _mapping(data.get("media"), "media")
    source_file = media.get("source_file")
    if not isinstance(source_file, str) or not source_file.strip():
        raise ProjectConfigError("'media.source_file' must be a non-empty path")
    audio_stream_index = media.get("audio_stream_index")
    if audio_stream_index is not None and (
        isinstance(audio_stream_index, bool) or not isinstance(audio_stream_index, int) or audio_stream_index < 0
    ):
        raise ProjectConfigError("'media.audio_stream_index' must be a non-negative ffprobe stream index")
    time_offset = media.get("time_offset_seconds", 0.0)
    try:
        time_offset = float(time_offset)
    except (TypeError, ValueError) as exc:
        raise ProjectConfigError("'media.time_offset_seconds' must be numeric") from exc
    if not math.isfinite(time_offset):
        raise ProjectConfigError("'media.time_offset_seconds' must be finite")

    audio = _mapping(data.get("audio"), "audio")
    sample_rate = audio.get("sample_rate_hz", 16000)
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or not 8000 <= sample_rate <= 96000:
        raise ProjectConfigError("'audio.sample_rate_hz' must be an integer between 8000 and 96000")
    policy = _mapping(audio.get("channel_policy"), "audio.channel_policy")
    mode = policy.get("mode")
    if mode == "select":
        channel = policy.get("channel_index")
        if isinstance(channel, bool) or not isinstance(channel, int) or channel < 0:
            raise ProjectConfigError("'audio.channel_policy.channel_index' must be a non-negative zero-based integer")
    elif mode == "downmix":
        if policy.get("method") != "mean":
            raise ProjectConfigError("The only currently supported downmix method is 'mean'")
    else:
        raise ProjectConfigError("'audio.channel_policy.mode' must be either 'select' or 'downmix'")

    asr = _mapping(data.get("asr"), "asr")
    if not isinstance(asr.get("backend"), str) or not asr["backend"].strip():
        raise ProjectConfigError("'asr.backend' must be a non-empty string")

    embedding = _mapping(data.get("speaker_embedding"), "speaker_embedding")
    if not isinstance(embedding.get("backend"), str) or not embedding["backend"].strip():
        raise ProjectConfigError("'speaker_embedding.backend' must be a non-empty string")
    if not isinstance(embedding.get("model_path"), str) or not embedding["model_path"].strip():
        raise ProjectConfigError("'speaker_embedding.model_path' must be a non-empty path")
    if not isinstance(embedding.get("model_id"), str) or not embedding["model_id"].strip():
        raise ProjectConfigError("'speaker_embedding.model_id' must be a stable non-empty model identifier")
    revision = embedding.get("revision")
    if revision is not None and not isinstance(revision, str):
        raise ProjectConfigError("'speaker_embedding.revision' must be a string or null")
    dimension = embedding.get("dimension")
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
        raise ProjectConfigError("'speaker_embedding.dimension' must be a positive integer")
    if embedding.get("normalization", "l2") != "l2":
        raise ProjectConfigError("Current speaker embedding pipeline requires L2 normalization")
    preprocessing_id = embedding.get("preprocessing_profile_id")
    if not isinstance(preprocessing_id, str) or not preprocessing_id.strip():
        raise ProjectConfigError("'speaker_embedding.preprocessing_profile_id' must be a non-empty string")
    embedding_rate = embedding.get("sample_rate_hz", sample_rate)
    if isinstance(embedding_rate, bool) or not isinstance(embedding_rate, int) or embedding_rate <= 0:
        raise ProjectConfigError("'speaker_embedding.sample_rate_hz' must be a positive integer")
    if embedding_rate != sample_rate:
        raise ProjectConfigError(
            "'audio.sample_rate_hz' must match 'speaker_embedding.sample_rate_hz' "
            "for the current embedding pipeline"
        )

    diarization = _mapping(data.get("diarization"), "diarization")
    segmentation = _mapping(diarization.get("segmentation"), "diarization.segmentation")
    _positive_number(segmentation.get("pause_seconds", 0.3),
                     "diarization.segmentation.pause_seconds", allow_zero=True)
    _positive_number(segmentation.get("min_turn_seconds", 0.3),
                     "diarization.segmentation.min_turn_seconds")
    if "split_on_punctuation" in segmentation and not isinstance(segmentation["split_on_punctuation"], bool):
        raise ProjectConfigError("'diarization.segmentation.split_on_punctuation' must be boolean")

    clustering = _mapping(diarization.get("clustering"), "diarization.clustering")
    threshold = _positive_number(clustering.get("distance_threshold", 0.75),
                                 "diarization.clustering.distance_threshold", allow_zero=True)
    if threshold > 2:
        raise ProjectConfigError("'diarization.clustering.distance_threshold' must be at most 2")
    _positive_number(clustering.get("short_turn_seconds", 0.8),
                     "diarization.clustering.short_turn_seconds", allow_zero=True)

    registry = diarization.get("registry", {})
    if registry is not None:
        registry = _mapping(registry, "diarization.registry")
        match_threshold = registry.get("match_score_threshold")
        if match_threshold is not None:
            value = _positive_number(match_threshold,
                                     "diarization.registry.match_score_threshold",
                                     allow_zero=True)
            if value > 1:
                raise ProjectConfigError("'diarization.registry.match_score_threshold' must be at most 1")
        minimum_margin = registry.get("minimum_margin", 0.05)
        margin_value = _positive_number(
            minimum_margin, "diarization.registry.minimum_margin", allow_zero=True
        )
        if margin_value > 2:
            raise ProjectConfigError("'diarization.registry.minimum_margin' must be at most 2")
        minimum_group = registry.get("min_group_seconds", 4.0)
        _positive_number(
            minimum_group, "diarization.registry.min_group_seconds", allow_zero=True
        )
        registry_file = registry.get("file")
        if registry_file is not None and (
            not isinstance(registry_file, str) or not registry_file.strip()
        ):
            raise ProjectConfigError("'diarization.registry.file' must be a non-empty path")
        speaker_catalog = registry.get("speaker_catalog")
        if speaker_catalog is not None and (
            not isinstance(speaker_catalog, str) or not speaker_catalog.strip()
        ):
            raise ProjectConfigError("'diarization.registry.speaker_catalog' must be a non-empty path")

    paths = data.get("paths", {})
    if paths is not None:
        paths = _mapping(paths, "paths")
        for key, value in paths.items():
            if not isinstance(value, str) or not value.strip():
                raise ProjectConfigError(f"'paths.{key}' must be a non-empty path")

    return dict(data)


@dataclass(frozen=True)
class ProjectProfile:
    """Validated project profile with paths resolved relative to its JSON file."""

    data: dict[str, Any]
    config_path: Path

    @property
    def root_dir(self) -> Path:
        return self.config_path.parent

    @property
    def project_id(self) -> str:
        return self.data["project_id"]

    @property
    def source_language(self) -> str:
        return self.data["languages"]["source"]

    @property
    def target_language(self) -> str:
        return self.data["languages"]["target"]

    def resolve_path(self, value: str | Path) -> Path:
        path = Path(value).expanduser()
        return path if path.is_absolute() else (self.root_dir / path).resolve()

    @property
    def source_media_path(self) -> Path:
        return self.resolve_path(self.data["media"]["source_file"])

    @property
    def embedding_model_path(self) -> Path:
        return self.resolve_path(self.data["speaker_embedding"]["model_path"])

    @property
    def output_dir(self) -> Path:
        return self.resolve_path(self.data.get("paths", {}).get("output_dir", "output"))

    @property
    def work_dir(self) -> Path:
        return self.resolve_path(self.data.get("paths", {}).get("work_dir", "work"))

    @property
    def audio_loader_kwargs(self) -> dict[str, Any]:
        audio = self.data["audio"]
        policy = audio["channel_policy"]
        result: dict[str, Any] = {
            "target_sample_rate": audio.get("sample_rate_hz", 16000),
            "time_offset_seconds": float(self.data["media"].get("time_offset_seconds", 0.0)),
        }
        stream_index = self.data["media"].get("audio_stream_index")
        if stream_index is not None:
            result["audio_stream_index"] = stream_index
        if policy["mode"] == "select":
            result["channel_index"] = policy["channel_index"]
        else:
            result["downmix"] = policy["method"]
        return result


def load_project_profile(path: str | Path) -> ProjectProfile:
    """Load, validate and resolve a project profile JSON file."""
    config_path = Path(path).expanduser().resolve()
    try:
        data = json.loads(config_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProjectConfigError(f"Cannot read project profile {config_path}: {exc}") from exc
    validated = validate_project_config(data)
    return ProjectProfile(data=validated, config_path=config_path)
