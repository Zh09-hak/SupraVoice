#!/usr/bin/env python3
"""Apply a reviewed, ID-based correction manifest to any dialogue CSV.

Example:
    python scripts/supravoice_apply_text_corrections.py \
      --input results/dub/scene3_dub_script.csv \
      --corrections reference/transcription_corrections/scene3.json \
      --output results/dub/scene3_dub_script_corrected.csv

The tool is audio- and game-independent. It requires stable line IDs and exact
expected source text so corrections cannot silently drift onto different lines.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from supravoice.transcripts import TranscriptError, apply_corrections_to_csv  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Input dialogue CSV")
    parser.add_argument("--corrections", required=True, type=Path, help="Version-1 JSON correction manifest")
    parser.add_argument("--output", required=True, type=Path, help="Output CSV; input is never overwritten implicitly")
    parser.add_argument("--scene-id", help="Optional expected scene ID")
    parser.add_argument("--id-field", default="line_id", help="CSV column containing stable line IDs")
    parser.add_argument("--text-field", default="text", help="CSV column containing dialogue text")
    parser.add_argument("--allow-source-mismatch", action="store_true",
                        help="Continue despite mismatches; mismatched corrections are still NOT applied")
    parser.add_argument("--report", type=Path, help="Optional JSON validation report")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        summary = apply_corrections_to_csv(
            args.input, args.corrections, args.output,
            id_field=args.id_field, text_field=args.text_field,
            scene_id=args.scene_id, strict=not args.allow_source_mismatch,
        )
    except TranscriptError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved: {args.output}")
    if summary["issues"]:
        print("Warning: unresolved issues remain; inspect the report before using this script for dubbing.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
