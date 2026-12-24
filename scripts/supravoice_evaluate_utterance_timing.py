#!/usr/bin/env python3
"""Evaluate utterance boundaries against independent manual annotations."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from supravoice.evaluation.utterance_timing import evaluate_utterance_timing


def read_reference(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"Reference CSV does not exist: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("Reference CSV has no header")
        required = {
            "annotation_id", "line_id", "reference_start_seconds",
            "reference_end_seconds", "reference_status",
        }
        missing = sorted(required.difference(reader.fieldnames))
        if missing:
            raise ValueError("Reference CSV is missing columns: " + ", ".join(missing))
        return [dict(row) for row in reader]


def read_alignment(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"Alignment JSON does not exist: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid alignment JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Alignment JSON must contain an object")
    return data


def run(reference: str, alignment: str, output: str) -> dict[str, Any]:
    reference_path = Path(reference).expanduser()
    alignment_path = Path(alignment).expanduser()
    output_path = Path(output).expanduser()
    report = evaluate_utterance_timing(read_reference(reference_path), read_alignment(alignment_path))
    report["inputs"] = {
        "reference_file": reference_path.as_posix(),
        "alignment_file": alignment_path.as_posix(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary_path.replace(output_path)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate utterance boundary timestamps against manual audio references."
    )
    parser.add_argument("--reference", required=True, help="manual utterance reference CSV")
    parser.add_argument("--alignment", required=True, help="WhisperX alignment JSON")
    parser.add_argument("--output", required=True, help="evaluation JSON output")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        report = run(args.reference, args.alignment, args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "evaluation_status": report["evaluation_status"],
        "summary": report["summary"],
        "source_window": report["predictors"]["source_window"]["metrics"]["all"],
        "aligned_word_envelope": report["predictors"]["aligned_word_envelope"]["metrics"]["all"],
        "output": args.output,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
