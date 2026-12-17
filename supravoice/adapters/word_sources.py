"""Load external word timestamp files through the common transcript contract."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

from .contracts import (
    AdapterError,
    ModelIdentity,
    WordTranscript,
    normalize_word_records,
)

_EVENT_ONLY = re.compile(r"^\s*\*[^*]+\*\s*$")


class PrecomputedWordTimestampsLoader:
    """Load word timestamps exported by any compatible external recognizer."""

    model = ModelIdentity("precomputed_words", "external_word_timestamps")

    def load(self, path: str | Path) -> WordTranscript:
        source = Path(path).expanduser()
        try:
            data = json.loads(source.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AdapterError(f"Cannot read word timestamp file {source}: {exc}") from exc

        records: Any = data
        if isinstance(data, Mapping):
            records = data.get("words")
        if not isinstance(records, list):
            raise AdapterError(
                "Precomputed word timestamps must be a JSON array or an object containing a 'words' array"
            )
        words = normalize_word_records(records)
        return WordTranscript(
            words=words,
            model=self.model,
            source_kind="precomputed",
            timing_quality="source_provided",
            metadata={"source_path": str(source.resolve())},
        )


class WhisperXAlignmentLoader:
    """Load word timestamps from a WhisperX-style alignment export.

    This consumes an alignment result; it does not run WhisperX itself.
    Non-speech rows explicitly marked as event-only are excluded by default.
    """

    model = ModelIdentity("whisperx_alignment", "whisperx_alignment_export")

    def __init__(self, *, include_event_rows: bool = False) -> None:
        self.include_event_rows = include_event_rows

    def load(self, path: str | Path) -> WordTranscript:
        source = Path(path).expanduser()
        try:
            data = json.loads(source.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AdapterError(f"Cannot read alignment file {source}: {exc}") from exc
        if not isinstance(data, Mapping) or not isinstance(data.get("aligned_records"), list):
            raise AdapterError("WhisperX alignment JSON must contain an 'aligned_records' array")

        records: list[Mapping[str, Any]] = []
        for index, segment in enumerate(data["aligned_records"], start=1):
            if not isinstance(segment, Mapping):
                raise AdapterError(f"Aligned record #{index} must be an object")
            source_text = str(segment.get("source_text", ""))
            event_only = (
                segment.get("type") in {"non_speech", "event"}
                or bool(_EVENT_ONLY.fullmatch(source_text))
            )
            if event_only and not self.include_event_rows:
                continue
            word_items = segment.get("words", [])
            if not isinstance(word_items, list):
                raise AdapterError(f"Aligned record #{index} 'words' must be an array")
            for item in word_items:
                if isinstance(item, Mapping) and (
                    ("start" in item or "start_seconds" in item)
                    and ("end" in item or "end_seconds" in item)
                ):
                    records.append(item)

        words = normalize_word_records(records)
        model_id = str(data.get("model") or self.model.model_id)
        model = ModelIdentity(
            backend=self.model.backend,
            model_id=model_id,
            revision=str(data["model_revision"]) if data.get("model_revision") is not None else None,
        )
        return WordTranscript(
            words=words,
            model=model,
            source_kind="alignment",
            timing_quality="forced_alignment",
            metadata={"source_path": str(source.resolve()), "record_count": len(data["aligned_records"])},
        )
