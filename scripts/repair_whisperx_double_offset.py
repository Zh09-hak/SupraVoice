#!/usr/bin/env python3
"""Repair a WhisperX test JSON whose word timestamps received the source offset twice.

The script does not rerun alignment. It reads clip_local_result and
original_timeline_result, verifies the double-offset pattern, subtracts exactly
one source offset from original-timeline word timestamps, and writes a new file.
Segment timestamps are left untouched because they were shifted only once.
"""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
from typing import Any


def close(a: Any, b: Any, tol: float = 0.002) -> bool:
    return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(float(a) - float(b)) <= tol


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("json_file", help="Existing whisperx_alignment_test.json")
    parser.add_argument("--output", default=None, help="Output file; default adds _fixed before .json")
    args = parser.parse_args()

    src = Path(args.json_file).expanduser().resolve()
    if not src.is_file():
        raise SystemExit(f"File not found: {src}")
    data = json.loads(src.read_text(encoding="utf-8"))
    offset = float(data["original_audio_offset_seconds"])
    local = data["clip_local_result"]
    global_result = data["original_timeline_result"]

    local_segments = local.get("segments", [])
    global_segments = global_result.get("segments", [])
    if len(local_segments) != len(global_segments):
        raise SystemExit("Segment counts differ; refusing to repair automatically.")

    # Confirm segment timestamps were shifted once.
    for ls, gs in zip(local_segments, global_segments):
        for field in ("start", "end"):
            if not close(gs.get(field), float(ls[field]) + offset):
                raise SystemExit(f"Segment {field} does not show a single offset; refusing to repair.")

    # Detect whether the word timestamps have the offset twice or once.
    double_checks = []
    single_checks = []
    for ls, gs in zip(local_segments, global_segments):
        lw = ls.get("words", [])
        gw = gs.get("words", [])
        if len(lw) != len(gw):
            raise SystemExit("Word counts differ; refusing to repair automatically.")
        for a, b in zip(lw, gw):
            for field in ("start", "end"):
                av, bv = a.get(field), b.get(field)
                if isinstance(av, (int, float)) and isinstance(bv, (int, float)):
                    double_checks.append(close(bv, float(av) + 2 * offset))
                    single_checks.append(close(bv, float(av) + offset))

    if double_checks and all(double_checks):
        repaired = copy.deepcopy(data)
        for segment in repaired["original_timeline_result"].get("segments", []):
            for word in segment.get("words", []):
                for field in ("start", "end"):
                    value = word.get(field)
                    if isinstance(value, (int, float)):
                        word[field] = round(float(value) - offset, 4)
        for word in repaired["original_timeline_result"].get("word_segments", []):
            for field in ("start", "end"):
                value = word.get(field)
                if isinstance(value, (int, float)):
                    word[field] = round(float(value) - offset, 4)
        status = "repaired_double_offset"
    elif single_checks and all(single_checks):
        repaired = data
        status = "already_correct_single_offset"
    else:
        raise SystemExit("Word timestamps do not consistently show one or two offsets; refusing to modify.")

    repaired.setdefault("timestamp_repair", {})["status"] = status
    repaired["timestamp_repair"]["source_offset_seconds"] = offset
    repaired["timestamp_repair"]["details"] = (
        "Removed one extra source offset from word timestamps. Segment timestamps were already correct."
        if status == "repaired_double_offset" else
        "No change needed; word timestamps already had exactly one source offset."
    )

    out = Path(args.output).expanduser().resolve() if args.output else src.with_name(src.stem + "_fixed.json")
    out.write_text(json.dumps(repaired, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Status: {status}")
    print(f"Source offset: {offset:.4f} s")
    print(f"Saved: {out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
