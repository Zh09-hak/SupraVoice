#!/usr/bin/env python3
"""Batch word-level forced alignment for SupraVoice using WhisperX.

This script DOES NOT run ASR. It reads an existing Whisper transcription JSON,
loads the full source WAV once, loads the English wav2vec2 aligner once, and
aligns each ASR segment against a padded window on the ORIGINAL audio timeline.

Unlike the earlier clip-based test, all timestamps returned by WhisperX are
already absolute source timestamps. No clip offset is added or subtracted.

Supported input shape: any JSON containing one or more arrays of objects with
numeric `start`, numeric `end`, and string `text` fields. The script recursively
finds candidate arrays, prefers arrays named `segments` / `asr_segments`, and
selects the most complete candidate. It excludes VAD-only and word-level arrays.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterable

EXCLUDED_PATH_PARTS = {
    "vad", "vad_intervals", "word_segments", "words", "phones", "chars",
    "alignment", "aligned", "clip_local_result", "original_timeline_result",
}
PREFERRED_NAMES = {"segments", "asr_segments", "transcription_segments", "whisper_segments"}


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def normalise_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _candidate_quality(path: tuple[str, ...], items: list[Any]) -> tuple[int, int, int]:
    name = path[-1].lower() if path else ""
    preferred = 1 if name in PREFERRED_NAMES else 0
    valid_count = sum(
        1 for x in items
        if isinstance(x, dict)
        and is_number(x.get("start"))
        and is_number(x.get("end"))
        and isinstance(x.get("text"), str)
        and x.get("text", "").strip()
    )
    return (valid_count, preferred, len(items))


def find_asr_segments(root: Any) -> tuple[list[dict[str, Any]], str]:
    candidates: list[tuple[tuple[str, ...], list[Any]]] = []

    def walk(node: Any, path: tuple[str, ...] = ()) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                key_s = str(key)
                lowered_path = {p.lower() for p in path + (key_s,)}
                if isinstance(value, list):
                    if not (lowered_path & EXCLUDED_PATH_PARTS):
                        valid = [
                            x for x in value
                            if isinstance(x, dict)
                            and is_number(x.get("start"))
                            and is_number(x.get("end"))
                            and isinstance(x.get("text"), str)
                            and x.get("text", "").strip()
                        ]
                        if valid:
                            candidates.append((path + (key_s,), valid))
                    # Still inspect nested records; some export formats group ASR
                    # segments under each VAD interval/result object.
                    for i, item in enumerate(value):
                        if isinstance(item, (dict, list)):
                            walk(item, path + (key_s, f"[{i}]"))
                elif isinstance(value, (dict, list)):
                    walk(value, path + (key_s,))
        elif isinstance(node, list):
            for i, item in enumerate(node):
                if isinstance(item, (dict, list)):
                    walk(item, path + (f"[{i}]",))

    walk(root)
    if not candidates:
        raise ValueError(
            "Could not find ASR segments. Expected an array of objects with numeric "
            "'start', 'end' and non-empty string 'text' fields."
        )

    # Prefer an explicit `segments` path; among candidates with the same
    # preference choose the largest valid list.
    candidates.sort(key=lambda item: _candidate_quality(item[0], item[1]), reverse=True)
    chosen_path, chosen = candidates[0]

    # Keep stable source order, remove exact duplicate records that can occur
    # when a wrapper repeats the same result object.
    unique: list[dict[str, Any]] = []
    seen: set[tuple[float, float, str]] = set()
    for i, raw in enumerate(chosen):
        start = float(raw["start"])
        end = float(raw["end"])
        text = normalise_text(raw["text"])
        key = (round(start, 4), round(end, 4), text.casefold())
        if key in seen:
            continue
        seen.add(key)
        item = copy.deepcopy(raw)
        item["start"] = start
        item["end"] = end
        item["text"] = text
        item["_source_index"] = i
        item["_source_id"] = raw.get("id", i)
        unique.append(item)

    unique.sort(key=lambda x: (x["start"], x["end"], str(x["_source_id"])))
    return unique, ".".join(chosen_path)


def load_corrections(path: Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    rules = data.get("rules", []) if isinstance(data, dict) else None
    if not isinstance(rules, list):
        raise ValueError("Corrections JSON must contain a top-level 'rules' array.")
    for i, rule in enumerate(rules):
        if not isinstance(rule, dict):
            raise ValueError(f"Correction rule #{i} must be an object.")
    return rules


def apply_corrections(segments: list[dict[str, Any]], rules: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    output: list[dict[str, Any]] = []
    log: list[dict[str, Any]] = []

    for seg in segments:
        current = copy.deepcopy(seg)
        original_text = current["text"]
        start = float(current["start"])
        excluded = False
        needs_manual_review = False

        for rule in rules:
            name = str(rule.get("name", "unnamed_rule"))
            lo = float(rule.get("start_min", -math.inf))
            hi = float(rule.get("start_max", math.inf))
            if not (lo <= start <= hi):
                continue

            fullmatch = rule.get("exclude_if_fullmatch")
            if fullmatch:
                if re.fullmatch(str(fullmatch), current["text"], flags=re.IGNORECASE):
                    excluded = True
                    log.append({
                        "segment_id": current["_source_id"],
                        "source_start": start,
                        "rule": name,
                        "action": "excluded_segment",
                        "before": current["text"],
                    })
                    break

            pattern = rule.get("pattern")
            if pattern is not None:
                flags = re.IGNORECASE if rule.get("ignore_case", True) else 0
                replacement = str(rule.get("replacement", ""))
                new_text, count = re.subn(str(pattern), replacement, current["text"], flags=flags)
                if count:
                    new_text = normalise_text(new_text)
                    old_text = current["text"]
                    current["text"] = new_text
                    needs_manual_review = needs_manual_review or bool(rule.get("needs_manual_review", False))
                    log.append({
                        "segment_id": current["_source_id"],
                        "source_start": start,
                        "rule": name,
                        "action": "text_replaced" if new_text else "text_became_empty",
                        "before": old_text,
                        "after": new_text,
                        "matches": count,
                    })
                    if not new_text:
                        excluded = True
                        break

        if not excluded and current["text"]:
            current["_original_text"] = original_text
            current["_needs_manual_review"] = needs_manual_review
            output.append(current)

    return output, log


def make_alignment_window(
    index: int,
    segments: list[dict[str, Any]],
    audio_duration: float,
    padding: float,
) -> tuple[float, float]:
    seg = segments[index]
    start = max(0.0, float(seg["start"]) - padding)
    end = min(audio_duration, float(seg["end"]) + padding)

    # Avoid letting context padding cross deeply into a neighbouring ASR
    # segment. A midpoint boundary is used only when there is a positive gap.
    if index > 0:
        prev_end = float(segments[index - 1]["end"])
        cur_start = float(seg["start"])
        if prev_end <= cur_start:
            start = max(start, (prev_end + cur_start) / 2.0)
    if index + 1 < len(segments):
        cur_end = float(seg["end"])
        next_start = float(segments[index + 1]["start"])
        if cur_end <= next_start:
            end = min(end, (cur_end + next_start) / 2.0)

    if end <= start:
        raise ValueError(
            f"Invalid alignment window for ASR segment {seg['_source_id']}: "
            f"{start:.3f}..{end:.3f}"
        )
    return round(start, 4), round(end, 4)


def collect_words(aligned_segments: Iterable[dict[str, Any]], source_id: Any) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []
    for seg in aligned_segments:
        for word in seg.get("words", []) or []:
            words.append({
                "source_segment_id": source_id,
                "word": word.get("word", ""),
                "start": word.get("start"),
                "end": word.get("end"),
                "score": word.get("score"),
            })
    return words


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Align existing ASR segments with WhisperX on the original full audio timeline."
    )
    parser.add_argument("--audio", required=True, help="Original full WAV audio path.")
    parser.add_argument("--input-json", required=True, help="Existing transcription.json from the Whisper/VAD batch stage.")
    parser.add_argument("--output", default=None, help="Output JSON path (default: beside input as whisperx_alignment.json).")
    parser.add_argument("--corrections", default=None, help="Optional JSON file with reviewed text corrections/exclusions.")
    parser.add_argument("--padding", type=float, default=0.65, help="Context padding around every ASR segment, seconds (default: 0.65).")
    parser.add_argument("--device", choices=["cpu"], default="cpu", help="Alignment device. CPU is the supported baseline for this AMD/Windows setup.")
    parser.add_argument("--low-score-threshold", type=float, default=0.45, help="Flag words below this alignment score for review.")
    parser.add_argument("--start-index", type=int, default=0, help="First sorted ASR segment to process (0-based).")
    parser.add_argument("--limit", type=int, default=None, help="Optional maximum number of ASR segments to process, for a partial test.")
    args = parser.parse_args()

    audio_path = Path(args.audio).expanduser().resolve()
    input_path = Path(args.input_json).expanduser().resolve()
    if not audio_path.is_file():
        print(f"ERROR: Original audio not found: {audio_path}", file=sys.stderr)
        return 2
    if not input_path.is_file():
        print(f"ERROR: Input transcription JSON not found: {input_path}", file=sys.stderr)
        return 2
    if args.padding < 0 or args.padding > 5:
        print("ERROR: --padding must be between 0 and 5 seconds.", file=sys.stderr)
        return 2

    output_path = (Path(args.output).expanduser().resolve() if args.output
                   else input_path.with_name("whisperx_alignment.json"))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        raw_json = json.loads(input_path.read_text(encoding="utf-8-sig"))
        asr_segments, source_path = find_asr_segments(raw_json)
        corrections = load_corrections(Path(args.corrections).expanduser().resolve() if args.corrections else None)
        asr_segments, correction_log = apply_corrections(asr_segments, corrections)

        print(f"Input JSON: {input_path}")
        print(f"Detected ASR segment array: {source_path}")
        print(f"ASR segments after corrections: {len(asr_segments)}")
        if correction_log:
            print(f"Correction actions: {len(correction_log)}")
        else:
            print("Correction actions: 0")

        print("Loading original audio (16 kHz mono via WhisperX loader)...")
        import whisperx
        audio = whisperx.load_audio(str(audio_path))
        audio_duration = len(audio) / 16000.0
        if audio_duration <= 0:
            raise ValueError("Audio decoded to zero samples.")
        print(f"Original audio duration: {audio_duration:.3f} s")

        # Check that timestamps appear to be on the original audio timeline.
        max_end = max(float(x["end"]) for x in asr_segments)
        min_start = min(float(x["start"]) for x in asr_segments)
        if min_start < -0.05 or max_end > audio_duration + 2.0:
            raise ValueError(
                f"ASR timestamps ({min_start:.3f}..{max_end:.3f}) do not fit original audio "
                f"duration ({audio_duration:.3f} s). They may be clip-local instead of absolute."
            )
        if audio_duration > 120 and max_end < audio_duration * 0.30:
            raise ValueError(
                f"Latest ASR segment ends at {max_end:.2f}s, but audio is {audio_duration:.2f}s. "
                "This looks like a clip-local/incomplete transcript, not a full-scene timeline."
            )

        print(f"Loading English wav2vec2 alignment model once ({args.device})...")
        model_a, metadata = whisperx.load_align_model(language_code="en", device=args.device)

        selected = asr_segments[args.start_index:]
        if args.limit is not None:
            selected = selected[:args.limit]
        if not selected:
            raise ValueError("No ASR segments selected. Check --start-index and --limit.")

        aligned_records: list[dict[str, Any]] = []
        all_words: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []
        low_score_words: list[dict[str, Any]] = []
        invalid_word_times: list[dict[str, Any]] = []
        started = time.perf_counter()

        total = len(selected)
        for count, seg in enumerate(selected, start=1):
            seg_start = float(seg["start"])
            seg_end = float(seg["end"])
            if not (0 <= seg_start < seg_end <= audio_duration + 0.01):
                failures.append({"segment_id": seg["_source_id"], "reason": "invalid_source_timestamps", "start": seg_start, "end": seg_end})
                continue

            try:
                window_start, window_end = make_alignment_window(
                    count - 1 + args.start_index, asr_segments, audio_duration, args.padding
                )
                # WhisperX's align() uses each input segment's start/end to crop
                # the full waveform internally. Passing absolute windows means
                # returned timestamps are already on the original source timeline.
                one_input = [{
                    "start": window_start,
                    "end": window_end,
                    "text": seg["text"],
                }]
                result = whisperx.align(
                    one_input,
                    model_a,
                    metadata,
                    audio,
                    args.device,
                    return_char_alignments=False,
                    print_progress=False,
                )
                aligned_segments = result.get("segments", []) or []
                words = collect_words(aligned_segments, seg["_source_id"])

                if not words:
                    failures.append({
                        "segment_id": seg["_source_id"],
                        "reason": "no_word_alignment_returned",
                        "source_text": seg["text"],
                        "window": [window_start, window_end],
                    })

                for word in words:
                    wstart, wend = word.get("start"), word.get("end")
                    if not (is_number(wstart) and is_number(wend) and 0 <= float(wstart) <= float(wend) <= audio_duration + 0.01):
                        invalid_word_times.append({**word, "reason": "invalid_or_out_of_range_timestamp"})
                    score = word.get("score")
                    if is_number(score) and float(score) < args.low_score_threshold:
                        low_score_words.append({**word, "note": "Review acoustically; this is an alignment score, not ASR confidence."})
                all_words.extend(words)

                aligned_records.append({
                    "source_segment_id": seg["_source_id"],
                    "source_segment_index": seg["_source_index"],
                    "source_start": round(seg_start, 4),
                    "source_end": round(seg_end, 4),
                    "alignment_window_start": window_start,
                    "alignment_window_end": window_end,
                    "source_text": seg.get("_original_text", seg["text"]),
                    "aligned_text_input": seg["text"],
                    "manual_review_required": bool(seg.get("_needs_manual_review", False)),
                    "aligned_segments": aligned_segments,
                    "words": words,
                    "status": "aligned" if words else "no_word_alignment",
                })
            except Exception as exc:
                failures.append({
                    "segment_id": seg["_source_id"],
                    "reason": f"{type(exc).__name__}: {exc}",
                    "source_text": seg["text"],
                    "source_start": seg_start,
                    "source_end": seg_end,
                })

            if count == 1 or count % 10 == 0 or count == total:
                elapsed = time.perf_counter() - started
                print(f"[{count:>3}/{total}] aligned_records={len(aligned_records)} failures={len(failures)} elapsed={elapsed:.1f}s")
                # Incremental checkpoint: if the process stops, retain work so far.
                checkpoint = {
                    "engine": "WhisperX wav2vec2 forced alignment",
                    "device": args.device,
                    "source_audio": str(audio_path),
                    "input_transcription_json": str(input_path),
                    "input_segment_array_path": source_path,
                    "audio_duration_seconds": round(audio_duration, 4),
                    "timestamps": "Absolute source timeline; no per-clip offset was applied.",
                    "padding_seconds": args.padding,
                    "processed_segments": count,
                    "total_selected_segments": total,
                    "aligned_records": aligned_records,
                    "word_segments": all_words,
                    "failures": failures,
                    "low_score_words": low_score_words,
                    "invalid_word_timestamps": invalid_word_times,
                    "corrections_applied": correction_log,
                    "status": "partial",
                }
                partial_path = output_path.with_name(output_path.stem + ".partial.json")
                partial_path.write_text(json.dumps(checkpoint, ensure_ascii=False, indent=2), encoding="utf-8")

        elapsed = time.perf_counter() - started
        # Sort flat word list by absolute time, stable for same-start cases.
        all_words.sort(key=lambda x: (
            float(x["start"]) if is_number(x.get("start")) else math.inf,
            float(x["end"]) if is_number(x.get("end")) else math.inf,
            str(x.get("source_segment_id")),
        ))

        payload = {
            "engine": "WhisperX wav2vec2 forced alignment",
            "device": args.device,
            "source_audio": str(audio_path),
            "input_transcription_json": str(input_path),
            "input_segment_array_path": source_path,
            "audio_duration_seconds": round(audio_duration, 4),
            "timestamps": {
                "timebase": "absolute_seconds_from_original_audio_start",
                "offset_applied": False,
                "explanation": "The complete original audio was loaded once. Alignment windows use absolute source start/end times, so no clip offset is added.",
            },
            "configuration": {
                "language": "en",
                "padding_seconds": args.padding,
                "device": args.device,
                "low_score_threshold": args.low_score_threshold,
                "asr_was_rerun": False,
                "vad_was_rerun": False,
            },
            "summary": {
                "input_segments_after_corrections": len(asr_segments),
                "selected_segments": total,
                "aligned_records": len(aligned_records),
                "word_count": len(all_words),
                "failed_segments": len(failures),
                "low_score_words": len(low_score_words),
                "invalid_word_timestamps": len(invalid_word_times),
                "processing_seconds": round(elapsed, 3),
            },
            "aligned_records": aligned_records,
            "word_segments": all_words,
            "failures": failures,
            "low_score_words": low_score_words,
            "invalid_word_timestamps": invalid_word_times,
            "corrections_applied": correction_log,
            "notes": [
                "Alignment scores are diagnostics, not ASR confidence and not automatic deletion criteria.",
                "ASR text is not rewritten by the aligner. Review and correct text before final dubbing.",
                "Non-speech vocalizations such as laughter remain in the source audio but are not represented as lexical words unless separately annotated.",
                "This output preserves source ASR segment IDs and texts for traceability.",
            ],
            "status": "complete",
        }
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n========== COMPLETE ==========")
        print(f"Selected segments: {total}")
        print(f"Aligned records: {len(aligned_records)}")
        print(f"Words: {len(all_words)}")
        print(f"Failed segments: {len(failures)}")
        print(f"Low-score words: {len(low_score_words)}")
        print(f"Invalid word timestamps: {len(invalid_word_times)}")
        print(f"Processing time: {elapsed:.2f} s")
        print(f"Saved: {output_path}")
        return 0 if not failures and not invalid_word_times else 1

    except Exception as exc:
        print("ERROR: Batch forced alignment failed.", file=sys.stderr)
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
