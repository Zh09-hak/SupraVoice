#!/usr/bin/env python3
"""Extract one audio stream from an FFmpeg-supported media file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from supravoice.media import MediaInputError, probe_media, select_audio_stream  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Audio or video source file")
    parser.add_argument("--audio-stream-index", type=int, help="absolute ffprobe stream index")
    parser.add_argument("--ffprobe", default="ffprobe", help="ffprobe executable")
    args = parser.parse_args()
    try:
        probe = probe_media(args.input, ffprobe_binary=args.ffprobe)
        streams = [
            {
                "index": item.get("index"),
                "codec_name": item.get("codec_name"),
                "sample_rate": item.get("sample_rate"),
                "channels": item.get("channels"),
                "channel_layout": item.get("channel_layout"),
                "language": (item.get("tags") or {}).get("language"),
                "title": (item.get("tags") or {}).get("title"),
            }
            for item in probe.get("streams", [])
            if item.get("codec_type") == "audio"
        ]
        selected = select_audio_stream(probe, args.audio_stream_index)
    except MediaInputError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    print(json.dumps({
        "input": str(args.input.resolve()),
        "container": probe.get("format", {}).get("format_name"),
        "audio_streams": streams,
        "selected_stream_index": selected.get("index"),
    }, ensure_ascii=False, indent=2))
    print("Use --audio-stream-index with a selected stream in your project profile or pipeline command.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
