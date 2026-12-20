#!/usr/bin/env python3
"""WhisperX forced-alignment test with safe timestamp offset handling.

This script aligns a supplied, already-reviewed transcript. It does not run ASR.
It stores clip-local and original-source timestamps. The top-level word_segments
list is rebuilt from the *unshifted* result to avoid applying the source offset
 twice when WhisperX shares word dictionaries between segments and word_segments.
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


def _shift_item(item: dict[str, Any], offset: float) -> dict[str, Any]:
    shifted = copy.deepcopy(item)
    for field in ("start", "end"):
        value = shifted.get(field)
        if isinstance(value, (int, float)):
            shifted[field] = round(float(value) + offset, 4)
    return shifted


def shift_times_to_original_timeline(result: dict[str, Any], offset: float) -> dict[str, Any]:
    """Shift every timestamp exactly once, including WhisperX word segments."""
    shifted = copy.deepcopy(result)

    shifted_segments = []
    for original_segment in result.get("segments", []):
        segment = _shift_item(original_segment, offset)
        segment["words"] = [
            _shift_item(word, offset)
            for word in original_segment.get("words", [])
        ]
        shifted_segments.append(segment)
    shifted["segments"] = shifted_segments

    # Build from the ORIGINAL result, not from the deep-copied/shifted object.
    # WhisperX may share word dictionaries between segments[*].words and
    # word_segments; mutating both aliases would add the offset twice.
    if "word_segments" in result:
        shifted["word_segments"] = [
            _shift_item(word, offset)
            for word in result.get("word_segments", [])
        ]

    return shifted


def collect_low_score_words(result: dict[str, Any], threshold: float = 0.45) -> list[dict[str, Any]]:
    flagged = []
    for segment in result.get("segments", []):
        for word in segment.get("words", []):
            score = word.get("score")
            if isinstance(score, (int, float)) and score < threshold:
                flagged.append({
                    "word": word.get("word", ""),
                    "start": word.get("start"),
                    "end": word.get("end"),
                    "score": score,
                    "note": "Review acoustically; score is an alignment diagnostic, not proof the word is wrong.",
                })
    return flagged


def main() -> int:
    parser = argparse.ArgumentParser(description="WhisperX forced alignment (no ASR).")
    parser.add_argument("audio", help="Input padded WAV file.")
    parser.add_argument("--offset", type=float, default=9.4,
                        help="Original-source start time of this WAV in seconds (default: 9.4).")
    parser.add_argument("--output", default=None,
                        help="Output JSON path (default: beside audio as whisperx_alignment_test_v2.json).")
    args = parser.parse_args()

    audio_path = Path(args.audio).expanduser().resolve()
    if not audio_path.is_file():
        print(f"ERROR: Audio file not found: {audio_path}", file=sys.stderr)
        return 2

    output_path = (Path(args.output).expanduser().resolve() if args.output
                   else audio_path.parent / "whisperx_alignment_test_v2.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import whisperx
        import numpy as np

        print("Loading audio...")
        audio = whisperx.load_audio(str(audio_path))
        duration = len(audio) / 16000.0
        if duration <= 0:
            raise ValueError("Audio decoded to zero samples.")

        print(f"Audio: {audio_path}")
        print(f"Duration: {duration:.3f} s")
        print("Device: CPU")
        print("Loading English wav2vec2 alignment model...")
        device = "cpu"
        model_a, metadata = whisperx.load_align_model(language_code="en", device=device)
        input_segments = [{"start": 0.0, "end": duration, "text": TRANSCRIPT}]

        print("Running forced alignment (ASR is not being run)...")
        aligned = whisperx.align(
            input_segments, model_a, metadata, audio, device,
            return_char_alignments=False,
        )
        original_timeline = shift_times_to_original_timeline(aligned, args.offset)

        # Defensive validation: global word timestamps must equal local + offset.
        checks = []
        for local_segment, global_segment in zip(
            aligned.get("segments", []), original_timeline.get("segments", [])
        ):
            for local_word, global_word in zip(
                local_segment.get("words", []), global_segment.get("words", [])
            ):
                for field in ("start", "end"):
                    lv, gv = local_word.get(field), global_word.get(field)
                    if isinstance(lv, (int, float)) and isinstance(gv, (int, float)):
                        checks.append(abs((gv - lv) - args.offset) < 1e-4)
        if checks and not all(checks):
            raise RuntimeError("Timestamp offset validation failed for one or more words.")

        payload = {
            "engine": "WhisperX wav2vec2 forced alignment",
            "device": device,
            "audio_file": str(audio_path),
            "audio_duration_seconds": round(duration, 4),
            "original_audio_offset_seconds": args.offset,
            "transcript_used": TRANSCRIPT,
            "clip_local_result": aligned,
            "original_timeline_result": original_timeline,
            "quality_review": {
                "low_score_threshold": 0.45,
                "low_score_words": collect_low_score_words(aligned),
                "warning": "Alignment scores are diagnostics, not ASR confidence or automatic deletion criteria.",
                "timestamp_offset_validation": "passed",
            },
        }
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        print("\n========== ALIGNMENT SUMMARY ==========")
        for segment in aligned.get("segments", []):
            print(f"Segment {segment.get('start')} -> {segment.get('end')}: {segment.get('text', '')}")
            for word in segment.get("words", []):
                start, end = word.get("start"), word.get("end")
                label = word.get("word", "")
                score = word.get("score")
                if isinstance(start, (int, float)) and isinstance(end, (int, float)):
                    print(f"  {start:8.3f} - {end:8.3f}  {label:<16} score={score}")
                else:
                    print(f"  UNALIGNED: {label}")
        print(f"\nSaved: {output_path}")
        print("Timestamp offset validation: PASSED")
        print("Original-timeline segment and word timestamps are shifted exactly once.")
        return 0

    except Exception as exc:
        print("ERROR: WhisperX alignment failed.", file=sys.stderr)
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
