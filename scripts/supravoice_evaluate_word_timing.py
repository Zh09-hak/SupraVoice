#!/usr/bin/env python3
"""Evaluate word boundaries against independent manual reference annotations."""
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
from supravoice.evaluation.word_timing import evaluate_word_timing

def read_reference(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"Reference CSV does not exist: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("Reference CSV has no header")
        required = {"annotation_id", "sample_partition", "line_id", "word_index", "token",
                    "reference_start_seconds", "reference_end_seconds", "reference_status"}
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
    rp, ap, op = Path(reference).expanduser(), Path(alignment).expanduser(), Path(output).expanduser()
    data = read_alignment(ap)
    report = evaluate_word_timing(read_reference(rp), data)
    report["inputs"] = {"reference_file": rp.as_posix(), "alignment_file": ap.as_posix()}
    report["alignment_provenance"] = {key: data.get(key) for key in ("model", "backend", "language", "device")}
    op.parent.mkdir(parents=True, exist_ok=True)
    temp = op.with_suffix(op.suffix + ".tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(op)
    return report

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate WhisperX word timestamps against manual boundaries.")
    parser.add_argument("--reference", required=True, help="manual reference annotation CSV")
    parser.add_argument("--alignment", required=True, help="alignment JSON input")
    parser.add_argument("--output", required=True, help="evaluation JSON output")
    return parser

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        report = run(args.reference, args.alignment, args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps({"evaluation_status": report["evaluation_status"], "summary": report["summary"],
                      "metrics": report["metrics"]["all"], "output": args.output}, ensure_ascii=False))

if __name__ == "__main__":
    main()
