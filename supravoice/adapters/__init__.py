"""Pluggable model adapters used by the game-audio localization pipeline."""

from .contracts import (
    ASRAdapter,
    AlignmentAdapter,
    AdapterError,
    EmbeddingAdapter,
    ModelIdentity,
    WordRecord,
    WordTimestampLoader,
    WordTranscript,
    normalize_word_records,
)
from .factory import create_embedding_adapter, create_word_transcript

__all__ = [
    "ASRAdapter",
    "AlignmentAdapter",
    "EmbeddingAdapter",
    "AdapterError",
    "ModelIdentity",
    "WordRecord",
    "WordTimestampLoader",
    "WordTranscript",
    "normalize_word_records",
    "create_embedding_adapter",
    "create_word_transcript",
]
