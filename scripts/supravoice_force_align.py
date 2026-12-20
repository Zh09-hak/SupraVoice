#!/usr/bin/env python3
"""Forced-align reviewed dialogue text against source audio with WhisperX.

The input is a dialogue CSV exported by supravoice_dub_script.py (or a JSON
manifest). This command never runs ASR, changes the transcript, or writes to
the speaker registry.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from supravoice.adapters import AdapterError, create_alignment_adapter
from supravoice.media import load_source_mono_audio
from supravoice.project import ProjectConfigError, load_project_profile

SAMPLE_RATE = 16_000
_EVENT_ONLY = re.compile(r"^\s*\*[^*]+\*\s*$")


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"Input manifest does not exist: {path}")
    suffix = path.suffix.casefold()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise ValueError("Input CSV has no header row")
            return [dict(row) for row in reader]
    if suffix == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON manifest: {exc}") from exc
        if isinstance(data, dict):
            rows = data.get("utterances", data.get("segments"))
        else:
            rows = data
        if not isinstance(rows, list):
            raise ValueError("JSON manifest must be an array or contain an 'utterances' array")
        return rows
    raise ValueError("Input manifest must be a .csv or .json file")


def load_utterances(
    path: str | Path,
    *,
    id_column: str = "line_id",
    start_column: str = "start",
    end_column: str = "end",
    text_column: str = "text",
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Read and validate stable line IDs and time windows from CSV/JSON."""
    source = Path(path).expanduser()
    rows = _read_rows(source)
    required = (id_column, start_column, end_column, text_column)
    utterances: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row_index, row in enumerate(rows, start=2 if source.suffix.casefold() == ".csv" else 1):
        if not isinstance(row, dict):
            raise ValueError(f"Manifest row {row_index} must be an object")
        missing = [key for key in required if key not in row]
        if missing:
            raise ValueError(
                f"Manifest row {row_index} is missing required columns/keys: {', '.join(missing)}"
            )
        line_id = str(row[id_column] or "").strip()
        text = str(row[text_column] or "").strip()
        if not line_id:
            raise ValueError(f"Manifest row {row_index} has an empty {id_column!r}")
        if line_id in seen_ids:
            raise ValueError(f"Duplicate line ID {line_id!r} in manifest")
        seen_ids.add(line_id)
        try:
            start = float(row[start_column])
            end = float(row[end_column])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Manifest row {row_index} has non-numeric timestamps") from exc
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            raise ValueError(
                f"Manifest row {row_index} must satisfy finite 0 <= start < end"
            )
        utterances.append({
            "line_id": line_id,
            "start": start,
            "end": end,
            "text": text,
            "source_row": row_index,
            "source_group": row.get("group"),
            "character": row.get("character"),
            "low_confidence": row.get("low_confidence"),
            "source_type": row.get("type"),
        })
    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be a positive integer")
        utterances = utterances[:limit]
    if not utterances:
        raise ValueError("Manifest contains no utterances")
    return utterances


def _source_to_audio_time(seconds: float, timeline_offset_seconds: float) -> float:
    """Convert a source-media timestamp to the zero-based decoded waveform timeline."""
    try:
        value = float(seconds)
        offset = float(timeline_offset_seconds)
    except (TypeError, ValueError) as exc:
        raise ValueError("timestamps and timeline offset must be numeric") from exc
    if not math.isfinite(value) or not math.isfinite(offset):
        raise ValueError("timestamps and timeline offset must be finite")
    return value - offset


def _mark_overlaps(utterances: list[dict[str, Any]]) -> None:
    """Mark all overlapping source windows without changing their timestamps."""
    ordered = sorted(range(len(utterances)), key=lambda i: (utterances[i]["start"], utterances[i]["end"]))
    active: list[int] = []
    for index in ordered:
        current = utterances[index]
        active = [other for other in active if utterances[other]["end"] > current["start"]]
        if active:
            current["overlap_detected"] = True
            for other in active:
                utterances[other]["overlap_detected"] = True
        else:
            current["overlap_detected"] = False
        active.append(index)


def _collect_word_overlaps(aligned_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Report overlapping aligned word intervals across distinct utterances.

    This is separate from the source-row overlap flag. Word-level overlaps are
    candidates for review; they are not automatically classified as audible
    simultaneous speech and their timestamps are never altered.
    """
    items: list[dict[str, Any]] = []
    for record_index, record in enumerate(aligned_records):
        record["word_overlap_detected"] = False
        line_id = str(record.get("line_id", ""))
        for word_index, word in enumerate(record.get("words") or []):
            try:
                start = float(word["start"])
                end = float(word["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if not math.isfinite(start) or not math.isfinite(end) or end <= start:
                continue
            items.append({
                "record_index": record_index,
                "line_id": line_id,
                "word_index": word_index,
                "word": str(word.get("word", "")),
                "start": start,
                "end": end,
                "alignment_score": word.get("alignment_score"),
            })

    items.sort(key=lambda item: (item["start"], item["end"], item["line_id"], item["word_index"]))
    active: list[dict[str, Any]] = []
    overlaps: list[dict[str, Any]] = []
    for current in items:
        active = [previous for previous in active if previous["end"] > current["start"]]
        for previous in active:
            if previous["record_index"] == current["record_index"]:
                continue
            overlap_start = max(previous["start"], current["start"])
            overlap_end = min(previous["end"], current["end"])
            if overlap_end <= overlap_start:
                continue

            aligned_records[previous["record_index"]]["word_overlap_detected"] = True
            aligned_records[current["record_index"]]["word_overlap_detected"] = True

            first = {
                "line_id": previous["line_id"],
                "word_index": previous["word_index"],
                "word": previous["word"],
            }
            second = {
                "line_id": current["line_id"],
                "word_index": current["word_index"],
                "word": current["word"],
            }
            if previous["alignment_score"] is not None:
                first["alignment_score"] = previous["alignment_score"]
            if current["alignment_score"] is not None:
                second["alignment_score"] = current["alignment_score"]
            overlaps.append({
                "start": round(overlap_start, 4),
                "end": round(overlap_end, 4),
                "duration_seconds": round(overlap_end - overlap_start, 4),
                "first": first,
                "second": second,
                "review_status": "unreviewed_candidate",
            })
        active.append(current)

    return overlaps


def _resolve_inputs(args: argparse.Namespace):
    profile = None
    if args.config:
        try:
            profile = load_project_profile(args.config)
        except ProjectConfigError as exc:
            raise ValueError(str(exc)) from exc
    audio_path = Path(args.audio).expanduser() if args.audio else (
        profile.source_media_path if profile else None
    )
    language = args.language or (profile.source_language if profile else None)
    if audio_path is None:
        raise ValueError("Specify --audio or provide media.source_file in --config")
    if not language:
        raise ValueError("Specify --language or configure languages.source in --config")

    if profile:
        audio_kwargs = dict(profile.audio_loader_kwargs)
    else:
        audio_kwargs = {"time_offset_seconds": 0.0}
    audio_kwargs["target_sample_rate"] = SAMPLE_RATE
    if args.channel is not None:
        audio_kwargs["channel_index"] = args.channel
        audio_kwargs.pop("downmix", None)
    if args.downmix:
        audio_kwargs["downmix"] = args.downmix
        audio_kwargs.pop("channel_index", None)
    if args.audio_stream_index is not None:
        audio_kwargs["audio_stream_index"] = args.audio_stream_index
    return audio_path, language, audio_kwargs


def run(args: argparse.Namespace) -> dict[str, Any]:
    audio_path, language, audio_kwargs = _resolve_inputs(args)
    utterances = load_utterances(
        args.input,
        id_column=args.id_column,
        start_column=args.start_column,
        end_column=args.end_column,
        text_column=args.text_column,
        limit=args.limit,
    )
    audio, audio_metadata = load_source_mono_audio(
        audio_path,
        target_sample_rate=SAMPLE_RATE,
        **{key: value for key, value in audio_kwargs.items() if key != "target_sample_rate"},
    )
    duration = len(audio) / float(SAMPLE_RATE)
    timeline_offset = float(audio_metadata.get("timeline_offset_seconds", 0.0))
    for utterance in utterances:
        utterance["audio_start"] = _source_to_audio_time(utterance["start"], timeline_offset)
        utterance["audio_end"] = _source_to_audio_time(utterance["end"], timeline_offset)
        if utterance["audio_start"] < -0.02 or utterance["audio_end"] > duration + 0.02:
            raise ValueError(
                f"{utterance['line_id']}: source interval "
                f"{utterance['start']:.3f}-{utterance['end']:.3f}s maps to decoded-audio "
                f"interval {utterance['audio_start']:.3f}-{utterance['audio_end']:.3f}s, "
                f"outside 0.000-{duration:.3f}s (timeline offset {timeline_offset:.3f}s)"
            )
        utterance["audio_start"] = max(0.0, utterance["audio_start"])
        utterance["audio_end"] = min(duration, utterance["audio_end"])
    _mark_overlaps(utterances)

    adapter = create_alignment_adapter(
        "whisperx",
        language=language,
        device=args.device,
        model_name=args.model_name,
        model_dir=args.model_dir,
        num_threads=args.threads,
    )

    aligned_records: list[dict[str, Any]] = []
    counts = {"aligned": 0, "partial": 0, "unaligned": 0, "skipped_event": 0, "skipped_empty": 0, "error": 0}
    for item_index, utterance in enumerate(utterances, start=1):
        source_text = utterance["text"]
        record: dict[str, Any] = {
            "line_id": utterance["line_id"],
            "source_text": source_text,
            "start": round(utterance["start"], 4),
            "end": round(utterance["end"], 4),
            "source_start": round(utterance["start"], 4),
            "source_end": round(utterance["end"], 4),
            "type": utterance["source_type"] or "speech",
            "words": [],
            "unaligned_words": [],
            "overlap_detected": bool(utterance.get("overlap_detected")),
            "word_overlap_detected": False,
        }
        if utterance["source_type"] in {"event", "non_speech"} or _EVENT_ONLY.fullmatch(source_text):
            record["type"] = "non_speech"
            record["status"] = "skipped_event"
            counts["skipped_event"] += 1
            aligned_records.append(record)
            continue
        if not source_text:
            record["status"] = "skipped_empty"
            counts["skipped_empty"] += 1
            aligned_records.append(record)
            continue

        window_start = max(0.0, utterance["audio_start"] - args.padding_seconds)
        window_end = min(duration, utterance["audio_end"] + args.padding_seconds)
        first = max(0, int(math.floor(window_start * SAMPLE_RATE)))
        last = min(len(audio), int(math.ceil(window_end * SAMPLE_RATE)))
        clip = audio[first:last]
        clip_start = first / float(SAMPLE_RATE)
        try:
            transcript = adapter.align(clip, SAMPLE_RATE, source_text, language=language)
            words = []
            for word in transcript.words:
                words.append({
                    "word": word.text,
                    "start": round(clip_start + word.start + timeline_offset, 4),
                    "end": round(clip_start + word.end + timeline_offset, 4),
                    **({"alignment_score": word.attributes["alignment_score"]}
                       if "alignment_score" in word.attributes else {}),
                })
            unaligned_words = list(transcript.metadata.get("unaligned_words", []))
            record["words"] = words
            record["unaligned_words"] = unaligned_words
            record["alignment_window"] = {
                "start": round(window_start + timeline_offset, 4),
                "end": round(window_end + timeline_offset, 4),
            }
            record["status"] = (
                "unaligned" if not words
                else "partial" if unaligned_words
                else "aligned"
            )
            counts[record["status"]] += 1
        except AdapterError as exc:
            record["status"] = "error"
            record["error"] = str(exc)
            counts["error"] += 1
        aligned_records.append(record)
        if item_index % 10 == 0 or item_index == len(utterances):
            print(f"Processed {item_index}/{len(utterances)} utterances", flush=True)

    word_overlap_regions = _collect_word_overlaps(aligned_records)

    output = {
        "schema_version": 1,
        "model": adapter.model.model_id,
        "model_revision": adapter.model.revision,
        "backend": "whisperx_alignment",
        "language": language,
        "device": args.device,
        "sample_rate_hz": SAMPLE_RATE,
        "timing_quality": "forced_alignment",
        "audio": {
            "source_file": Path(audio_path).name,
            "duration_seconds": round(duration, 4),
            "source_sample_rate": audio_metadata.get("source_sample_rate"),
            "source_channels": audio_metadata.get("source_channels"),
            "selected_channel_zero_based": audio_metadata.get("selected_channel_zero_based"),
            "downmix_policy": audio_metadata.get("downmix_policy"),
            "resampling": audio_metadata.get("resampling"),
            "audio_stream": audio_metadata.get("audio_stream"),
            "timeline_offset_seconds": audio_metadata.get("timeline_offset_seconds", 0.0),
            "timeline_offset_seconds": timeline_offset,
            "timestamps_follow_input_manifest_timebase": True,
        },
        "input": {
            "manifest_file": Path(args.input).name,
            "rows_processed": len(utterances),
            "limit": args.limit,
            "padding_seconds": args.padding_seconds,
        },
        "summary": {**counts, "word_overlap_region_count": len(word_overlap_regions)},
        "aligned_records": aligned_records,
        "word_overlap_regions": word_overlap_regions,
    }
    destination = Path(args.output).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(destination)
    print(f"Alignment report written to: {destination}")
    print("Summary: " + json.dumps(counts, ensure_ascii=False))
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Force-align reviewed dialogue text to source audio using WhisperX."
    )
    parser.add_argument("--config", help="optional universal project profile")
    parser.add_argument("--audio", help="source audio/media file; overrides project profile")
    parser.add_argument("--input", required=True, help="dialogue CSV or JSON manifest with line_id/start/end/text")
    parser.add_argument("--output", required=True, help="WhisperX-style aligned JSON output")
    parser.add_argument("--language", help="source language code; defaults to project languages.source")
    parser.add_argument("--device", default="cpu", help="WhisperX device (default: cpu)")
    parser.add_argument("--model-name", help="optional WhisperX alignment model name or Hugging Face model ID")
    parser.add_argument("--model-dir", help="optional model cache directory")
    parser.add_argument("--threads", type=int, default=4, help="CPU thread count")
    parser.add_argument("--padding-seconds", type=float, default=0.15,
                        help="extra audio around each input window (default: 0.15)")
    parser.add_argument("--limit", type=int, help="process only the first N manifest rows (pilot run)")
    parser.add_argument("--id-column", default="line_id")
    parser.add_argument("--start-column", default="start")
    parser.add_argument("--end-column", default="end")
    parser.add_argument("--text-column", default="text")
    channels = parser.add_mutually_exclusive_group()
    channels.add_argument("--channel", type=int, help="zero-based source channel selection")
    channels.add_argument("--downmix", choices=["mean"], help="explicitly average all source channels")
    parser.add_argument("--audio-stream-index", type=int, help="absolute ffprobe audio stream index")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("--threads must be positive")
    if not math.isfinite(args.padding_seconds) or args.padding_seconds < 0:
        parser.error("--padding-seconds must be finite and non-negative")
    try:
        run(args)
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
