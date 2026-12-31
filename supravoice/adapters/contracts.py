"""Stable data contracts for pluggable speech and speaker models.

Adapters translate library-specific outputs into these contracts. The pipeline
must not depend on a particular vendor's Python classes or JSON structures.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np


class AdapterError(RuntimeError):
    """Raised when a model adapter cannot produce a valid pipeline result."""


@dataclass(frozen=True)
class ModelIdentity:
    backend: str
    model_id: str
    revision: str | None = None

    def __post_init__(self) -> None:
        if not self.backend.strip():
            raise ValueError("model backend must be non-empty")
        if not self.model_id.strip():
            raise ValueError("model_id must be non-empty")
        if self.revision is not None and not isinstance(self.revision, str):
            raise ValueError("model revision must be a string or None")


@dataclass(frozen=True)
class WordRecord:
    """One word or token with timestamps in seconds on the supplied audio timeline."""

    text: str
    start: float
    end: float
    confidence: float | None = None
    attributes: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("word text must be a non-empty string")
        if not math.isfinite(float(self.start)) or not math.isfinite(float(self.end)):
            raise ValueError("word timestamps must be finite")
        if float(self.start) < 0 or float(self.end) <= float(self.start):
            raise ValueError("word timestamps must satisfy 0 <= start < end")
        if self.confidence is not None:
            value = float(self.confidence)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError("word confidence must be between 0 and 1")

    def to_mapping(self) -> dict[str, Any]:
        result = dict(self.attributes)
        result.update({
            "word": self.text,
            "start": float(self.start),
            "end": float(self.end),
        })
        if self.confidence is not None:
            result["confidence"] = float(self.confidence)
        return result


@dataclass(frozen=True)
class WordTranscript:
    """Normalized word-level transcript returned by ASR or a timestamp loader."""

    words: tuple[WordRecord, ...]
    model: ModelIdentity
    source_kind: str
    timing_quality: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.source_kind not in {"asr", "alignment", "precomputed"}:
            raise ValueError("source_kind must be asr, alignment, or precomputed")
        if not self.timing_quality.strip():
            raise ValueError("timing_quality must be non-empty")

    def to_mappings(self) -> list[dict[str, Any]]:
        return [word.to_mapping() for word in self.words]


@runtime_checkable
class ASRAdapter(Protocol):
    """Converts audio into normalized word-level ASR timestamps."""

    model: ModelIdentity

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int,
        *,
        language: str | None = None,
    ) -> WordTranscript:
        ...


@runtime_checkable
class AlignmentAdapter(Protocol):
    """Aligns supplied text against audio and returns word-level timestamps."""

    model: ModelIdentity

    def align(
        self,
        audio: np.ndarray,
        sample_rate: int,
        text: str,
        *,
        language: str | None = None,
    ) -> WordTranscript:
        ...


@runtime_checkable
class WordTimestampLoader(Protocol):
    """Loads a previously generated word-level timestamp file."""

    model: ModelIdentity

    def load(self, path: str | Path) -> WordTranscript:
        ...


@runtime_checkable
class EmbeddingAdapter(Protocol):
    """Extracts one normalized speaker embedding from a mono audio interval."""

    model: ModelIdentity
    sample_rate: int

    def embed(
        self,
        audio: np.ndarray,
        start_seconds: float,
        end_seconds: float,
        *,
        sample_rate: int,
    ) -> np.ndarray:
        ...


def normalize_word_records(
    records: Sequence[Mapping[str, Any]],
) -> tuple[WordRecord, ...]:
    """Normalize common ASR/alignment record shapes into stable word records.

    Accepts either 'word' or 'text', and either 'start'/'end' or
    'start_seconds'/'end_seconds'. Unknown source fields are retained.
    """
    normalized: list[tuple[int, WordRecord]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise AdapterError(f"Word record #{index + 1} must be a mapping")
        text = record.get("word", record.get("text"))
        start = record.get("start", record.get("start_seconds"))
        end = record.get("end", record.get("end_seconds"))
        confidence = record.get("confidence")
        if text is None or start is None or end is None:
            raise AdapterError(
                f"Word record #{index + 1} needs text/word, start, and end fields"
            )
        try:
            word = WordRecord(
                text=str(text).strip(),
                start=float(start),
                end=float(end),
                confidence=None if confidence is None else float(confidence),
                attributes={
                    key: value for key, value in record.items()
                    if key not in {
                        "word", "text", "start", "end",
                        "start_seconds", "end_seconds", "confidence",
                    }
                },
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise AdapterError(f"Invalid word record #{index + 1}: {exc}") from exc
        normalized.append((index, word))

    normalized.sort(key=lambda item: (item[1].start, item[1].end, item[0]))
    return tuple(word for _, word in normalized)
