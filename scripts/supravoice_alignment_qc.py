#!/usr/bin/env python3
"""Generate a non-destructive QC report for an existing WhisperX alignment JSON."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from supravoice.alignment_qc import analyze_alignment_quality, render_markdown_report


def run(args: argparse.Namespace) -> dict[str, Any]:
    source = Path(args.input).expanduser()
    if not source.is_file():
        raise ValueError(f"Alignment JSON does not exist: {source}")
    try:
        alignment = json.loads(source.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid alignment JSON: {exc}") from exc

    report = analyze_alignment_quality(
        alignment,
        crop_edge_threshold_seconds=args.crop_edge_threshold_seconds,
        low_score_threshold=args.low_score_threshold,
        boundary_edge_context_seconds=args.boundary_edge_context_seconds,
    )
    report["source"]["alignment_file"] = source.name

    destination = Path(args.output).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(destination)

    markdown_destination = (
        Path(args.markdown_output).expanduser()
        if args.markdown_output
        else destination.with_suffix(".md")
    )
    markdown_destination.parent.mkdir(parents=True, exist_ok=True)
    markdown_temporary = markdown_destination.with_suffix(markdown_destination.suffix + ".tmp")
    markdown_temporary.write_text(render_markdown_report(report), encoding="utf-8")
    markdown_temporary.replace(markdown_destination)

    print(f"QC JSON written to: {destination}")
    print(f"QC Markdown written to: {markdown_destination}")
    print("Summary: " + json.dumps(report["summary"], ensure_ascii=False))
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect an existing WhisperX alignment JSON without changing timestamps."
    )
    parser.add_argument("--input", required=True, help="existing WhisperX-style alignment JSON")
    parser.add_argument("--output", required=True, help="QC JSON output path")
    parser.add_argument(
        "--markdown-output",
        help="optional Markdown output path (default: same stem as --output)",
    )
    parser.add_argument(
        "--crop-edge-threshold-seconds",
        type=float,
        default=0.10,
        help="warn when first/last aligned word is this close to a crop edge (default: 0.10)",
    )
    parser.add_argument(
        "--low-score-threshold",
        type=float,
        default=0.50,
        help="warn for individual word scores below this value (default: 0.50)",
    )
    parser.add_argument(
        "--boundary-edge-context-seconds",
        type=float,
        default=0.15,
        help="experimental combined warning context for low-scoring first/last words near crop edges (default: 0.15)",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if (
        not math.isfinite(args.crop_edge_threshold_seconds)
        or args.crop_edge_threshold_seconds < 0
    ):
        parser.error("--crop-edge-threshold-seconds must be finite and non-negative")
    if (
        not math.isfinite(args.low_score_threshold)
        or not 0.0 <= args.low_score_threshold <= 1.0
    ):
        parser.error("--low-score-threshold must be finite and between 0 and 1")
    if (
        not math.isfinite(args.boundary_edge_context_seconds)
        or args.boundary_edge_context_seconds < 0
    ):
        parser.error("--boundary-edge-context-seconds must be finite and non-negative")
    try:
        run(args)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
