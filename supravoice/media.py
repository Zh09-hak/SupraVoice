"""Optional FFmpeg adapter for audio/video containers.

SoundFile remains the lightweight path for libsndfile-supported audio files.
This module handles broader FFmpeg-supported media and explicit audio-stream
selection, then delegates channel selection and resampling to audio.py.
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .audio import TARGET_SAMPLE_RATE, load_mono_audio


class MediaInputError(RuntimeError):
    """Raised when a media source cannot be probed or decoded."""


def probe_media(path: str | Path, *, ffprobe_binary: str = "ffprobe") -> dict[str, Any]:
    """Read container and stream metadata with ffprobe."""
    source = Path(path).expanduser()
    if not source.is_file():
        raise MediaInputError(f"Media source does not exist: {source}")
    command = [
        ffprobe_binary,
        "-v", "error",
        "-show_streams",
        "-show_format",
        "-of", "json",
        str(source),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise MediaInputError(
            "ffprobe was not found. Install FFmpeg or use a SoundFile-supported audio file."
        ) from exc
    if result.returncode != 0:
        raise MediaInputError(f"ffprobe failed for {source}: {result.stderr.strip()}")
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise MediaInputError(f"ffprobe returned invalid JSON for {source}") from exc
    if not isinstance(data, dict):
        raise MediaInputError("ffprobe output root must be a JSON object")
    return data


def select_audio_stream(
    probe: dict[str, Any],
    requested_index: int | None = None,
) -> dict[str, Any]:
    """Select an audio stream by absolute ffprobe stream index.

    Automatic selection is allowed only when exactly one audio stream exists.
    """
    streams = [
        item for item in probe.get("streams", [])
        if isinstance(item, dict) and item.get("codec_type") == "audio"
    ]
    if not streams:
        raise MediaInputError("The media file contains no audio streams")
    if requested_index is None:
        if len(streams) != 1:
            available = [item.get("index") for item in streams]
            raise MediaInputError(
                f"Media contains {len(streams)} audio streams {available}. "
                "Specify --audio-stream-index to select one explicitly."
            )
        return streams[0]
    matches = [item for item in streams if item.get("index") == requested_index]
    if not matches:
        available = [item.get("index") for item in streams]
        raise MediaInputError(
            f"Audio stream index {requested_index} is not present. Available indices: {available}"
        )
    return matches[0]


def _load_via_ffmpeg(
    source: Path,
    *,
    target_sample_rate: int,
    channel_index: int | None,
    downmix: str | None,
    audio_stream_index: int | None,
    ffmpeg_binary: str,
    ffprobe_binary: str,
    time_offset_seconds: float,
) -> tuple[Any, dict[str, Any]]:
    probe = probe_media(source, ffprobe_binary=ffprobe_binary)
    stream = select_audio_stream(probe, audio_stream_index)
    stream_index = int(stream["index"])

    with tempfile.TemporaryDirectory(prefix="supravoice_media_") as temporary_dir:
        extracted = Path(temporary_dir) / "extracted_audio.wav"
        command = [
            ffmpeg_binary,
            "-nostdin",
            "-hide_banner",
            "-loglevel", "error",
            "-y",
            "-i", str(source),
            "-map", f"0:{stream_index}",
            "-vn",
            "-sn",
            "-dn",
            "-c:a", "pcm_f32le",
            "-ar", str(target_sample_rate),
            "-f", "wav",
            str(extracted),
        ]
        try:
            result = subprocess.run(command, capture_output=True, text=True, check=False)
        except FileNotFoundError as exc:
            raise MediaInputError(
                "ffmpeg was not found. Install FFmpeg or use a SoundFile-supported audio file."
            ) from exc
        if result.returncode != 0 or not extracted.is_file():
            raise MediaInputError(f"ffmpeg failed to extract audio from {source}: {result.stderr.strip()}")

        audio, audio_metadata = load_mono_audio(
            extracted,
            target_sample_rate=target_sample_rate,
            channel_index=channel_index,
            downmix=downmix,
        )

    media_format = probe.get("format", {})
    try:
        stream_start_time = float(stream.get("start_time") or 0.0)
    except (TypeError, ValueError):
        stream_start_time = 0.0
    audio_metadata["source_path"] = str(source.resolve())
    audio_metadata["audio_stream_start_time_seconds"] = stream_start_time
    audio_metadata["additional_time_offset_seconds"] = time_offset_seconds
    audio_metadata["timeline_offset_seconds"] = stream_start_time + time_offset_seconds
    audio_metadata["media_demuxer"] = "ffmpeg"
    audio_metadata["container_format"] = media_format.get("format_name")
    audio_metadata["audio_stream"] = {
        "index": stream_index,
        "codec_name": stream.get("codec_name"),
        "sample_rate": stream.get("sample_rate"),
        "channels": stream.get("channels"),
        "channel_layout": stream.get("channel_layout"),
        "language": (stream.get("tags") or {}).get("language"),
        "title": (stream.get("tags") or {}).get("title"),
    }
    return audio, audio_metadata



def map_interval_to_source_timeline(
    start_seconds: float,
    end_seconds: float,
    audio_metadata: dict[str, Any],
) -> tuple[float, float]:
    """Map an interval on the extracted-audio timeline to the original media timeline."""
    try:
        start = float(start_seconds)
        end = float(end_seconds)
        offset = float(audio_metadata.get("timeline_offset_seconds", 0.0))
    except (TypeError, ValueError) as exc:
        raise ValueError("Interval boundaries and timeline offset must be numeric") from exc
    if not all(math.isfinite(value) for value in (start, end, offset)):
        raise ValueError("Interval boundaries and timeline offset must be finite")
    if start < 0 or end <= start:
        raise ValueError("Expected 0 <= start_seconds < end_seconds")
    return start + offset, end + offset

def load_source_mono_audio(
    path: str | Path,
    *,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
    channel_index: int | None = None,
    downmix: str | None = None,
    audio_stream_index: int | None = None,
    ffmpeg_binary: str = "ffmpeg",
    ffprobe_binary: str = "ffprobe",
    time_offset_seconds: float = 0.0,
) -> tuple[Any, dict[str, Any]]:
    """Load a media source through SoundFile, falling back to FFmpeg if needed.

    Explicit audio-stream selection forces FFmpeg so the chosen stream is honored.
    If FFmpeg demuxing is required and the file contains multiple audio streams,
    callers must supply an absolute stream index from ffprobe.
    """
    source = Path(path).expanduser()
    try:
        time_offset_seconds = float(time_offset_seconds)
    except (TypeError, ValueError) as exc:
        raise ValueError("time_offset_seconds must be numeric") from exc
    if not math.isfinite(time_offset_seconds):
        raise ValueError("time_offset_seconds must be finite")
    if audio_stream_index is not None:
        return _load_via_ffmpeg(
            source,
            target_sample_rate=target_sample_rate,
            channel_index=channel_index,
            downmix=downmix,
            audio_stream_index=audio_stream_index,
            ffmpeg_binary=ffmpeg_binary,
            ffprobe_binary=ffprobe_binary,
            time_offset_seconds=time_offset_seconds,
        )

    try:
        audio, audio_metadata = load_mono_audio(
            source,
            target_sample_rate=target_sample_rate,
            channel_index=channel_index,
            downmix=downmix,
        )
        audio_metadata["audio_stream_start_time_seconds"] = 0.0
        audio_metadata["additional_time_offset_seconds"] = time_offset_seconds
        audio_metadata["timeline_offset_seconds"] = time_offset_seconds
        return audio, audio_metadata
    except RuntimeError as direct_error:
        try:
            return _load_via_ffmpeg(
                source,
                target_sample_rate=target_sample_rate,
                channel_index=channel_index,
                downmix=downmix,
                audio_stream_index=None,
                ffmpeg_binary=ffmpeg_binary,
                ffprobe_binary=ffprobe_binary,
                time_offset_seconds=time_offset_seconds,
            )
        except MediaInputError as ffmpeg_error:
            raise MediaInputError(
                f"Could not read media directly ({direct_error}) or via FFmpeg ({ffmpeg_error})"
            ) from ffmpeg_error
