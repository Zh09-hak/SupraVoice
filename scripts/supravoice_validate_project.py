#!/usr/bin/env python3
"""Validate a universal SupraVoice project profile."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from supravoice.project import ProjectConfigError, load_project_profile  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Path to project.json")
    parser.add_argument(
        "--check-media",
        action="store_true",
        help="also verify that the configured source media file exists",
    )
    args = parser.parse_args()

    try:
        profile = load_project_profile(args.config)
    except ProjectConfigError as exc:
        print(f"Invalid project profile: {exc}", file=sys.stderr)
        return 2

    if args.check_media and not profile.source_media_path.is_file():
        print(f"Source media file not found: {profile.source_media_path}", file=sys.stderr)
        return 1

    summary = {
        "project_id": profile.project_id,
        "source_language": profile.source_language,
        "target_language": profile.target_language,
        "config_path": str(profile.config_path),
        "source_media": str(profile.source_media_path),
        "embedding_model": str(profile.embedding_model_path),
        "audio_loader_kwargs": profile.audio_loader_kwargs,
        "work_dir": str(profile.work_dir),
        "output_dir": str(profile.output_dir),
        "media_exists": profile.source_media_path.is_file(),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
