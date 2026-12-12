#!/usr/bin/env python3
"""Run local pyannote Community-1 diarization without TorchCodec file decoding.

Audio is decoded by the system FFmpeg executable to an in-memory float32
waveform, then supplied to pyannote as {waveform, sample_rate, uri}. This is
an officially supported pyannote input format and bypasses TorchCodec's
Windows DLL loading path.

The output preserves overlapping speaker turns. This is diarization only;
it does NOT separate speakers into isolated audio stems.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def build_overlap_regions(turns: list[dict[str, Any]], merge_gap: float = 0.03) -> list[dict[str, Any]]:
    """Build intervals where at least two distinct speakers are active."""
    boundaries = sorted({float(t["start"]) for t in turns} | {float(t["end"]) for t in turns})
    raw: list[dict[str, Any]] = []
    for left, right in zip(boundaries, boundaries[1:]):
        if right <= left:
            continue
        midpoint = (left + right) / 2.0
        active = sorted({
            str(turn["speaker"])
            for turn in turns
            if float(turn["start"]) <= midpoint < float(turn["end"])
        })
        if len(active) >= 2:
            if raw and raw[-1]["speakers"] == active and left - raw[-1]["end"] <= merge_gap:
                raw[-1]["end"] = round(right, 3)
            else:
                raw.append({"start": round(left, 3), "end": round(right, 3), "speakers": active})
    return raw


def decode_audio_with_ffmpeg(audio_path: Path, ffmpeg_exe: str, sample_rate: int = 16000):
    """Decode input audio to mono float32 PCM in memory; no TorchCodec involved."""
    import numpy as np
    import torch

    command = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel", "error",
        "-nostdin",
        "-i", str(audio_path),
        "-map", "0:a:0",
        "-vn",
        "-ac", "1",
        "-ar", str(sample_rate),
        "-acodec", "pcm_f32le",
        "-f", "f32le",
        "pipe:1",
    ]
    print("Decoding audio with FFmpeg to in-memory float32 waveform...")
    try:
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"FFmpeg executable not found: {ffmpeg_exe}. Check that ffmpeg is on PATH."
        ) from exc

    if completed.returncode != 0:
        stderr = completed.stderr.decode("utf-8", errors="replace")[-4000:]
        raise RuntimeError(f"FFmpeg decoding failed (exit {completed.returncode}):\n{stderr}")
    if not completed.stdout:
        raise RuntimeError("FFmpeg returned empty audio data.")
    if len(completed.stdout) % 4 != 0:
        raise RuntimeError(
            f"FFmpeg returned {len(completed.stdout)} bytes, not divisible by 4; invalid float32 PCM."
        )

    samples = np.frombuffer(completed.stdout, dtype="<f4").copy()
    if samples.size == 0 or not np.isfinite(samples).all():
        raise RuntimeError("Decoded waveform is empty or contains NaN/Inf samples.")

    # Pyannote expects shape (channels, time), with float waveform and sample rate.
    waveform = torch.from_numpy(samples).to(dtype=torch.float32).unsqueeze(0).contiguous()
    duration = waveform.shape[-1] / float(sample_rate)
    peak = float(waveform.abs().max().item()) if waveform.numel() else 0.0
    print(f"Decoded: {duration:.3f} s | {sample_rate} Hz | mono | peak={peak:.4f}")
    return waveform, sample_rate, duration


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Local pyannote Community-1 diarization with overlap preservation (TorchCodec bypass)."
    )
    parser.add_argument("--audio", required=True, help="Input audio file, preferably the full original WAV")
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument("--min-speakers", type=int, default=None)
    parser.add_argument("--max-speakers", type=int, default=None)
    parser.add_argument("--num-speakers", type=int, default=None)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable name or full path")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Decode sample rate (default: 16000)")
    args = parser.parse_args()

    audio_path = Path(args.audio).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    if not audio_path.is_file():
        print(f"ERROR: audio file not found: {audio_path}", file=sys.stderr)
        return 2
    if args.sample_rate <= 0:
        parser.error("--sample-rate must be positive")
    if args.num_speakers is not None and (args.min_speakers is not None or args.max_speakers is not None):
        parser.error("Use --num-speakers OR --min-speakers/--max-speakers, not both.")
    if args.min_speakers is not None and args.max_speakers is not None and args.min_speakers > args.max_speakers:
        parser.error("--min-speakers cannot exceed --max-speakers")

    ffmpeg_exe = shutil.which(args.ffmpeg)
    if ffmpeg_exe is None and Path(args.ffmpeg).is_file():
        ffmpeg_exe = str(Path(args.ffmpeg).resolve())
    if ffmpeg_exe is None:
        print(f"ERROR: FFmpeg executable not found: {args.ffmpeg}", file=sys.stderr)
        return 2

    try:
        import torch
        from pyannote.audio import Pipeline
        from pyannote.audio.pipelines.utils.hook import ProgressHook
    except Exception as exc:
        print("ERROR: could not import pyannote.audio / torch.", file=sys.stderr)
        print(f"Details: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3

    # Decode before loading the model to fail early on audio/tool problems.
    try:
        waveform, sample_rate, audio_duration = decode_audio_with_ffmpeg(
            audio_path, ffmpeg_exe, args.sample_rate
        )
    except Exception as exc:
        print("ERROR: audio decoding failed.", file=sys.stderr)
        print(f"Details: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 4

    print("Loading pyannote Community-1 model...")
    try:
        pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1")
        if pipeline is None:
            raise RuntimeError(
                "Pipeline.from_pretrained returned None. Check model access/terms and HF login."
            )
        pipeline.to(torch.device(args.device))
    except Exception as exc:
        print("ERROR: model loading failed.", file=sys.stderr)
        print("Check that you accepted the model conditions on Hugging Face and ran `hf auth login`.", file=sys.stderr)
        print(f"Details: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 5

    call_kwargs: dict[str, Any] = {}
    if args.num_speakers is not None:
        call_kwargs["num_speakers"] = args.num_speakers
    else:
        if args.min_speakers is not None:
            call_kwargs["min_speakers"] = args.min_speakers
        if args.max_speakers is not None:
            call_kwargs["max_speakers"] = args.max_speakers

    # IMPORTANT: passing a waveform mapping bypasses pyannote's path decoder
    # (TorchCodec) while keeping the complete original timeline.
    audio_input = {
        "waveform": waveform,
        "sample_rate": sample_rate,
        "uri": audio_path.stem,
    }

    print(f"Running diarization on in-memory audio: {audio_path}")
    try:
        with ProgressHook() as hook:
            diarize_output = pipeline(audio_input, hook=hook, **call_kwargs)
    except Exception as exc:
        print("ERROR: diarization inference failed.", file=sys.stderr)
        print(f"Details: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 6

    full_annotation = getattr(diarize_output, "speaker_diarization", diarize_output)
    exclusive_annotation = getattr(diarize_output, "exclusive_speaker_diarization", None)

    turns: list[dict[str, Any]] = []
    for segment, _, speaker in full_annotation.itertracks(yield_label=True):
        turns.append({
            "start": round(float(segment.start), 3),
            "end": round(float(segment.end), 3),
            "speaker": str(speaker),
        })
    turns.sort(key=lambda item: (item["start"], item["end"], item["speaker"]))

    exclusive_turns: list[dict[str, Any]] = []
    if exclusive_annotation is not None:
        for segment, _, speaker in exclusive_annotation.itertracks(yield_label=True):
            exclusive_turns.append({
                "start": round(float(segment.start), 3),
                "end": round(float(segment.end), 3),
                "speaker": str(speaker),
            })
        exclusive_turns.sort(key=lambda item: (item["start"], item["end"], item["speaker"]))

    overlap_regions = build_overlap_regions(turns)
    speakers = sorted({turn["speaker"] for turn in turns})
    max_active = max((len(region["speakers"]) for region in overlap_regions), default=1)
    total_overlap = sum(region["end"] - region["start"] for region in overlap_regions)

    result = {
        "engine": "pyannote.audio Community-1",
        "device": args.device,
        "source_audio": str(audio_path),
        "audio_duration_seconds": round(audio_duration, 3),
        "audio_decode": {
            "backend": "FFmpeg to in-memory float32 PCM",
            "sample_rate": sample_rate,
            "channels": 1,
            "torchcodec_used_for_audio_decode": False,
        },
        "processing_mode": "local_inference",
        "important": (
            "Use speaker_diarization for overlap-preserving turns. "
            "exclusive_speaker_diarization intentionally removes overlap."
        ),
        "summary": {
            "speaker_count": len(speakers),
            "speaker_labels": speakers,
            "speaker_turns": len(turns),
            "exclusive_turns": len(exclusive_turns),
            "overlap_regions": len(overlap_regions),
            "total_overlap_seconds": round(total_overlap, 3),
            "max_simultaneous_speakers_detected": max_active,
        },
        "speaker_diarization": turns,
        "exclusive_speaker_diarization": exclusive_turns,
        "overlap_regions": overlap_regions,
        "notes": [
            "Audio was decoded by FFmpeg and passed to pyannote as an in-memory waveform mapping; TorchCodec file decoding was bypassed.",
            "Diarization assigns speaker labels and overlapping time intervals; it does not create isolated audio stems.",
            "Speaker labels are anonymous cluster IDs and must be mapped to character names after listening.",
            "Three-to-four simultaneous speakers are a stress case; inspect the target scene acoustically.",
            "The exclusive diarization is included for comparison only; do not use it as the canonical dubbing timeline when overlap matters.",
        ],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temp_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    temp_path.replace(output_path)

    print("\n========== COMPLETE ==========")
    for key, value in result["summary"].items():
        print(f"{key}: {value}")
    print(f"Saved: {output_path}")
    print("NOTE: This is diarization, not voice separation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
