"""Factory functions for the model backends currently supported by SupraVoice."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .contracts import AdapterError, AlignmentAdapter, EmbeddingAdapter, WordTranscript
from .sherpa_onnx import (
    SherpaOnnxSpeakerEmbeddingAdapter,
    SherpaParakeetASRAdapter,
)
from .whisperx import WhisperXForcedAlignmentAdapter
from .word_sources import (
    PrecomputedWordTimestampsLoader,
    WhisperXAlignmentLoader,
)


def create_word_transcript(
    backend: str,
    *,
    audio: np.ndarray,
    sample_rate: int,
    words_path: str | Path | None = None,
    alignment_path: str | Path | None = None,
    model_path: str | Path | None = None,
    language: str | None = None,
    num_threads: int = 4,
    chunk_min_seconds: float = 18.0,
    chunk_max_seconds: float = 28.0,
    token_duration_seconds: float = 0.16,
    model_id: str | None = None,
    revision: str | None = None,
) -> WordTranscript:
    """Create normalized word timestamps from the configured project backend."""
    normalized_backend = str(backend).strip().casefold()
    if normalized_backend == "precomputed_words":
        if words_path is None:
            raise AdapterError("words_path is required for precomputed_words")
        return PrecomputedWordTimestampsLoader().load(words_path)
    if normalized_backend == "whisperx_alignment":
        if alignment_path is None:
            raise AdapterError("alignment_path is required for whisperx_alignment")
        return WhisperXAlignmentLoader().load(alignment_path)
    if normalized_backend == "sherpa_parakeet":
        if model_path is None:
            raise AdapterError("model_path is required for sherpa_parakeet")
        adapter = SherpaParakeetASRAdapter(
            model_path,
            num_threads=num_threads,
            chunk_min_seconds=chunk_min_seconds,
            chunk_max_seconds=chunk_max_seconds,
            token_duration_seconds=token_duration_seconds,
            sample_rate=sample_rate,
            model_id=model_id,
            revision=revision,
        )
        return adapter.transcribe(audio, sample_rate, language=language)
    raise AdapterError(
        f"Unsupported word source backend {backend!r}. Supported backends: "
        "sherpa_parakeet, whisperx_alignment, precomputed_words."
    )


def create_alignment_adapter(
    backend: str,
    *,
    language: str,
    device: str = "cpu",
    model_name: str | None = None,
    model_dir: str | Path | None = None,
    num_threads: int = 4,
    revision: str | None = None,
) -> AlignmentAdapter:
    """Create a live text-to-audio alignment adapter."""
    normalized_backend = str(backend).strip().casefold()
    if normalized_backend == "whisperx":
        return WhisperXForcedAlignmentAdapter(
            language,
            device=device,
            model_name=model_name,
            model_dir=model_dir,
            num_threads=num_threads,
            revision=revision,
        )
    raise AdapterError(
        f"Unsupported alignment backend {backend!r}. "
        "Currently implemented: whisperx."
    )


def create_embedding_adapter(
    backend: str,
    *,
    model_path: str | Path,
    num_threads: int = 4,
    sample_rate: int = 16000,
    model_id: str | None = None,
    revision: str | None = None,
) -> EmbeddingAdapter:
    """Create the speaker embedding adapter selected by a project profile."""
    normalized_backend = str(backend).strip().casefold()
    if normalized_backend == "sherpa_onnx":
        return SherpaOnnxSpeakerEmbeddingAdapter(
            model_path,
            num_threads=num_threads,
            sample_rate=sample_rate,
            model_id=model_id,
            revision=revision,
        )
    raise AdapterError(
        f"Unsupported speaker embedding backend {backend!r}. "
        "Currently implemented: sherpa_onnx."
    )
