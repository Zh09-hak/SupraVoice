"""Explicit audio ingestion and mono normalization for model adapters.

Multi-channel sources require an explicit channel selection or downmix policy.
This avoids silently averaging dialogue, music, effects, or alternate language tracks.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SAMPLE_RATE = 16_000


def load_mono_audio(
    path: str | Path,
    *,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
    channel_index: int | None = None,
    downmix: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load libsndfile-supported audio as mono float32 at the target sample rate.

    channel_index is zero-based. For multi-channel sources, callers must either
    select one channel or explicitly request downmix='mean'. The returned
    manifest records source and transformation metadata.
    """
    source = Path(path)
    if target_sample_rate <= 0:
        raise ValueError("target_sample_rate must be positive")
    if channel_index is not None and downmix is not None:
        raise ValueError("Choose either channel_index or downmix, not both")
    if downmix not in {None, "mean"}:
        raise ValueError("Unsupported downmix policy. Supported value: 'mean'.")

    try:
        audio, source_rate = sf.read(str(source), dtype="float32", always_2d=True)
    except Exception as exc:
        raise RuntimeError(f"Could not decode audio source {source}: {exc}") from exc
    if audio.size == 0 or audio.shape[0] == 0:
        raise RuntimeError(f"Audio source is empty: {source}")
    if source_rate <= 0:
        raise RuntimeError(f"Invalid source sample rate {source_rate} for {source}")
    if not np.isfinite(audio).all():
        raise RuntimeError(f"Audio contains NaN or infinite values: {source}")

    frame_count, channel_count = audio.shape
    selected_channel: int | None = None
    applied_downmix: str | None = None
    if channel_index is not None:
        if not 0 <= channel_index < channel_count:
            raise ValueError(
                f"channel_index={channel_index} is out of range for {channel_count}-channel audio"
            )
        mono = audio[:, channel_index]
        selected_channel = channel_index
    elif channel_count == 1:
        mono = audio[:, 0]
    elif downmix == "mean":
        mono = audio.mean(axis=1, dtype=np.float64).astype(np.float32)
        applied_downmix = "mean"
    else:
        raise ValueError(
            f"Source has {channel_count} channels. Select one with channel_index or explicitly set downmix='mean'."
        )

    if source_rate != target_sample_rate:
        divisor = math.gcd(int(source_rate), int(target_sample_rate))
        up = target_sample_rate // divisor
        down = int(source_rate) // divisor
        mono = resample_poly(mono, up, down).astype(np.float32, copy=False)
        resampling = {"method": "scipy.signal.resample_poly", "up": up, "down": down}
    else:
        mono = np.asarray(mono, dtype=np.float32)
        resampling = {"method": "none", "up": 1, "down": 1}

    manifest = {
        "source_path": str(source),
        "source_sample_rate": int(source_rate),
        "target_sample_rate": int(target_sample_rate),
        "source_channels": int(channel_count),
        "source_frames": int(frame_count),
        "duration_seconds": round(frame_count / float(source_rate), 6),
        "selected_channel_zero_based": selected_channel,
        "downmix_policy": applied_downmix,
        "resampling": resampling,
        "normalized_channels": 1,
        "normalized_samples": int(len(mono)),
    }
    return mono, manifest
