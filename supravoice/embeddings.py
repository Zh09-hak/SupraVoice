"""Reusable speaker embedding extraction."""

from __future__ import annotations

from typing import Any

import numpy as np

from .audio import TARGET_SAMPLE_RATE


def extract_embedding(
    extractor: Any,
    audio: np.ndarray,
    start_seconds: float,
    end_seconds: float,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Extract one L2-normalized embedding from a mono audio interval."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if not np.isfinite([start_seconds, end_seconds]).all():
        raise ValueError("Audio interval boundaries must be finite")
    if start_seconds < 0 or end_seconds <= start_seconds:
        raise ValueError("Expected 0 <= start_seconds < end_seconds")

    waveform = np.asarray(audio, dtype=np.float32)
    if waveform.ndim != 1:
        raise ValueError("audio must be a mono one-dimensional waveform")
    if not np.isfinite(waveform).all():
        raise ValueError("Audio contains NaN or infinite values")
    start_index = int(start_seconds * sample_rate)
    end_index = int(end_seconds * sample_rate)
    if start_index >= len(waveform) or end_index > len(waveform):
        duration = len(waveform) / float(sample_rate)
        raise ValueError(
            f"Audio interval [{start_seconds}, {end_seconds}] is outside "
            f"the {duration:.3f}s waveform"
        )

    segment = waveform[start_index:end_index]
    if segment.size == 0:
        raise ValueError("Selected audio interval contains no samples")

    stream = extractor.create_stream()
    stream.accept_waveform(sample_rate, segment)
    stream.input_finished()
    vector = np.asarray(extractor.compute(stream), dtype=np.float64).reshape(-1)
    if vector.size == 0 or not np.isfinite(vector).all():
        raise ValueError("Speaker embedding extractor returned an empty or invalid vector")
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise ValueError("Speaker embedding extractor returned a zero vector")
    return vector / norm
