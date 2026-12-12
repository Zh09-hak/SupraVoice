#!/usr/bin/env python3
"""Run local pyannote Community-1 diarization and preserve overlapping turns.

This script does NOT separate voices. It detects speaker turns (including overlaps)
so SupraVoice can identify the regions that need speaker separation and per-track
forced alignment.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def build_overlap_regions(turns: list[dict[str, Any]], merge_gap: float = 0.03) -> list[dict[str, Any]]:
    """Build intervals where >=2 distinct diarized speakers are active."""
    boundaries = sorted({float(t["start"]) for t in turns} | {float(t["end"]) for t in turns})
    raw: list[dict[str, Any]] = []
    for left, right in zip(boundaries, boundaries[1:]):
        if right <= left:
            continue
        mid = (left + right) / 2.0
        active = sorted({
            str(t["speaker"])
            for t in turns
            if float(t["start"]) <= mid < float(t["end"])
        })
        if len(active) >= 2:
            if raw and raw[-1]["speakers"] == active and left - raw[-1]["end"] <= merge_gap:
                raw[-1]["end"] = round(right, 3)
            else:
                raw.append({"start": round(left, 3), "end": round(right, 3), "speakers": active})
    return raw


def main() -> int:
    parser = argparse.ArgumentParser(description="Local overlap-aware diarization for SupraVoice")
    parser.add_argument("--audio", required=True, help="Original audio file (prefer the full mono WAV)")
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument("--min-speakers", type=int, default=None)
    parser.add_argument("--max-speakers", type=int, default=None)
    parser.add_argument("--num-speakers", type=int, default=None)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()

    audio_path = Path(args.audio).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    if not audio_path.is_file():
        print(f"ERROR: audio file not found: {audio_path}", file=sys.stderr)
        return 2
    if args.num_speakers is not None and (args.min_speakers is not None or args.max_speakers is not None):
        parser.error("Use --num-speakers OR --min-speakers/--max-speakers, not both.")
    if args.min_speakers is not None and args.max_speakers is not None and args.min_speakers > args.max_speakers:
        parser.error("--min-speakers cannot exceed --max-speakers")

    try:
        import torch
        from pyannote.audio import Pipeline
        from pyannote.audio.pipelines.utils.hook import ProgressHook
    except Exception as exc:
        print("ERROR: could not import pyannote.audio / torch.", file=sys.stderr)
        print(f"Details: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3

    print("Loading pyannote Community-1 model...")
    try:
        # Uses the Hugging Face token stored locally by `hf auth login`.
        pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1")
        if pipeline is None:
            raise RuntimeError("Pipeline.from_pretrained returned None. Check model access/terms and HF login.")
        pipeline.to(torch.device(args.device))
    except Exception as exc:
        print("ERROR: model loading failed.", file=sys.stderr)
        print("Check that you accepted the model conditions on Hugging Face and ran `hf auth login`.", file=sys.stderr)
        print(f"Details: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 4

    call_kwargs: dict[str, Any] = {}
    if args.num_speakers is not None:
        call_kwargs["num_speakers"] = args.num_speakers
    else:
        if args.min_speakers is not None:
            call_kwargs["min_speakers"] = args.min_speakers
        if args.max_speakers is not None:
            call_kwargs["max_speakers"] = args.max_speakers

    print(f"Running diarization on: {audio_path}")
    try:
        with ProgressHook() as hook:
            diarize_output = pipeline(str(audio_path), hook=hook, **call_kwargs)
    except Exception as exc:
        print("ERROR: diarization inference failed.", file=sys.stderr)
        print(f"Details: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 5

    full_annotation = getattr(diarize_output, "speaker_diarization", diarize_output)
    exclusive_annotation = getattr(diarize_output, "exclusive_speaker_diarization", None)

    turns: list[dict[str, Any]] = []
    for segment, _, speaker in full_annotation.itertracks(yield_label=True):
        turns.append({
            "start": round(float(segment.start), 3),
            "end": round(float(segment.end), 3),
            "speaker": str(speaker),
        })
    turns.sort(key=lambda x: (x["start"], x["end"], x["speaker"]))

    exclusive_turns: list[dict[str, Any]] = []
    if exclusive_annotation is not None:
        for segment, _, speaker in exclusive_annotation.itertracks(yield_label=True):
            exclusive_turns.append({
                "start": round(float(segment.start), 3),
                "end": round(float(segment.end), 3),
                "speaker": str(speaker),
            })
        exclusive_turns.sort(key=lambda x: (x["start"], x["end"], x["speaker"]))

    overlap_regions = build_overlap_regions(turns)
    speakers = sorted({t["speaker"] for t in turns})
    max_active = max((len(x["speakers"]) for x in overlap_regions), default=1)
    total_overlap = sum(x["end"] - x["start"] for x in overlap_regions)

    result = {
        "engine": "pyannote.audio Community-1",
        "device": args.device,
        "source_audio": str(audio_path),
        "audio_duration_seconds": round(float(getattr(full_annotation, "get_timeline", lambda: [])().extent().end), 3)
            if hasattr(full_annotation, "get_timeline") and len(full_annotation.get_timeline()) else None,
        "processing_mode": "local_inference",
        "important": "Use speaker_diarization for overlap-preserving turns. exclusive_speaker_diarization intentionally removes overlap.",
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
