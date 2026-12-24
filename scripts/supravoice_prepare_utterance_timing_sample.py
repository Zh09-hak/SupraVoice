#!/usr/bin/env python3
"""Convert the legacy word-sample sheet into one row per manual utterance span."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from supravoice.evaluation.utterance_timing import convert_word_annotations_to_utterances


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collapse repeated word rows into one utterance-level annotation per line."
    )
    parser.add_argument("--source", required=True, help="existing word-sample annotation CSV")
    parser.add_argument("--output", required=True, help="utterance-level reference CSV")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    source = Path(args.source).expanduser()
    output = Path(args.output).expanduser()
    if not source.is_file():
        parser.error(f"Source CSV does not exist: {source}")
    if output.exists() and not args.overwrite:
        parser.error(f"Output already exists; pass --overwrite to replace it: {output}")

    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            parser.error("Source CSV has no header")
        rows = [dict(row) for row in reader]

    try:
        converted = convert_word_annotations_to_utterances(rows)
    except ValueError as exc:
        parser.error(str(exc))

    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "annotation_id", "line_id", "sample_origin", "source_audio", "transcript_text",
        "source_window_start_seconds", "source_window_end_seconds",
        "reference_start_seconds", "reference_end_seconds", "reference_status",
        "reviewer", "source_annotation_ids", "notes",
    ]
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(converted)
    temporary.replace(output)

    counts = {}
    for row in converted:
        counts[row["reference_status"]] = counts.get(row["reference_status"], 0) + 1
    print({
        "utterances": len(converted),
        "status_counts": counts,
        "output": output.as_posix(),
    })


if __name__ == "__main__":
    main()
