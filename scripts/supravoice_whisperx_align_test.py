#!/usr/bin/env python3
"""Align a manually verified English transcript with WhisperX on CPU.

This script does NOT run ASR. It aligns the supplied transcript against an
existing WAV file, then stores both clip-local and original-timeline times.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any


TRANSCRIPT = (
    "Holy mother of God. "
    "Once everything's settled up, I'm calling the man I know, "
    "having him bring over three hookers. "
    "Boy, ain't no hooker ever stepping foot in this house. "
    "You sure? "
    "'Cause two of them are for you."
)


def shift_times_to_original_timeline(result: dict[str, Any], offset: float) -> dict[str, Any]:
    """Return a copy with segment and word times shifted by the source offset."""
    shifted = copy.deepcopy(result)
    for segment in shifted.get("segments", []):
        for field in ("start", "end"):
            value = segment.get(field)
            if isinstance(value, (int, float)):
                segment[field] = round(float(value) + offset, 4)
        for word in segment.get("words", []):
            for field in ("start", "end"):
                value = word.get(field)
                if isinstance(value, (int, float)):
                    word[field] = round(float(value) + offset, 4)
    for word in shifted.get("word_segments", []):
        for field in ("start", "end"):
            value = word.get(field)
            if isinstance(value, (int, float)):
                word[field] = round(float(value) + offset, 4)
    return shifted


def main() -> int:
    parser = argparse.ArgumentParser(
        description="WhisperX forced-alignment test using a supplied transcript (no ASR)."
    )
    parser.add_argument(
        "audio",
        nargs="?",
        default=r"C:\SupraVoice_Benchmark\results\mfa_alignment_padded_test\test_segment_003_padded.wav",
        help="Input padded WAV (default: previous MFA padded-test WAV).",
    )
    parser.add_argument(
        "--offset",
        type=float,
        default=9.4,
        help="The WAV's start time in the original source audio, in seconds (default: 9.4).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON path (default: beside input as whisperx_alignment_test.json).",
    )
    args = parser.parse_args()

    audio_path = Path(args.audio).expanduser().resolve()
    if not audio_path.is_file():
        print(f"ERROR: Audio file not found: {audio_path}", file=sys.stderr)
        print("Pass the actual path to test_segment_003_padded.wav as the first argument.", file=sys.stderr)
        return 2

    output_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else audio_path.parent / "whisperx_alignment_test.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import whisperx
    except Exception as exc:  # import errors can stem from torch/torchaudio binaries
        print("ERROR: Could not import WhisperX.", file=sys.stderr)
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        print("Check that WhisperX and its PyTorch/torchaudio dependencies installed in this environment.", file=sys.stderr)
        return 3

    print("Loading audio...")
    try:
        audio = whisperx.load_audio(str(audio_path))
        duration = len(audio) / 16000.0
        if duration <= 0:
            raise ValueError("Audio file decoded to zero samples.")

        print(f"Audio: {audio_path}")
        print(f"Duration: {duration:.3f} s")
        print("Device: CPU (no CUDA/ROCm required)")
        print("Loading English wav2vec2 alignment model...")

        device = "cpu"
        model_a, metadata = whisperx.load_align_model(language_code="en", device=device)

        # One full-clip segment preserves the leading/trailing silence and avoids
        # cutting words off with approximate per-utterance boundaries.
        input_segments = [{"start": 0.0, "end": duration, "text": TRANSCRIPT}]
        print("Running forced alignment (ASR is not being run)...")
        aligned = whisperx.align(
            input_segments,
            model_a,
            metadata,
            audio,
            device,
            return_char_alignments=False,
        )

        global_aligned = shift_times_to_original_timeline(aligned, args.offset)
        payload = {
            "engine": "WhisperX wav2vec2 forced alignment",
            "device": device,
            "audio_file": str(audio_path),
            "audio_duration_seconds": round(duration, 4),
            "original_audio_offset_seconds": args.offset,
            "transcript_used": TRANSCRIPT,
            "clip_local_result": aligned,
            "original_timeline_result": global_aligned,
        }
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        print("\n========== ALIGNMENT SUMMARY ==========")
        for segment in aligned.get("segments", []):
            print(f"Segment {segment.get('start')} -> {segment.get('end')}: {segment.get('text', '')}")
            for word in segment.get("words", []):
                start = word.get("start")
                end = word.get("end")
                text = word.get("word", "")
                if isinstance(start, (int, float)) and isinstance(end, (int, float)):
                    print(f"  {start:8.3f} - {end:8.3f}  {text}")
                else:
                    print(f"  UNALIGNED: {text}")
        print(f"\nSaved: {output_path}")
        print("Original-timeline timestamps are also included in the JSON.")
        return 0

    except Exception as exc:
        print("ERROR: WhisperX alignment failed.", file=sys.stderr)
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
