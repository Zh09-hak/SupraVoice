from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export short WAV clips for manual review of SupraVoice reference timestamps."
    )
    parser.add_argument(
        "--audio",
        type=Path,
        default=Path("samples/fmv_0200_channel03_full.wav"),
        help="Original source WAV (default: samples/fmv_0200_channel03_full.wav).",
    )
    parser.add_argument(
        "--queue",
        type=Path,
        default=Path("reference/fmv_0200_channel03_review_queue.csv"),
        help="Review queue CSV.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/reference_review_clips"),
        help="Directory for exported WAV clips.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.audio.is_file():
        raise FileNotFoundError(f"Source audio not found: {args.audio}")
    if not args.queue.is_file():
        raise FileNotFoundError(f"Review queue not found: {args.queue}")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg was not found in PATH.")

    args.output.mkdir(parents=True, exist_ok=True)

    with args.queue.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    exported = []
    skipped = []

    for row in rows:
        review_id = row.get("review_id", "").strip()
        try:
            start = float(row["listen_start"])
            end = float(row["listen_end"])
        except (KeyError, TypeError, ValueError):
            skipped.append((review_id, "missing or invalid listen window"))
            continue

        duration = end - start
        if not review_id or start < 0 or duration <= 0:
            skipped.append((review_id, "invalid review ID or time range"))
            continue

        output_file = args.output / f"{review_id}.wav"
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel", "error",
            "-y",
            "-ss", f"{start:.3f}",
            "-i", str(args.audio),
            "-t", f"{duration:.3f}",
            "-vn",
            "-ac", "1",
            "-ar", "48000",
            "-c:a", "pcm_s16le",
            str(output_file),
        ]

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            message = result.stderr.strip() or f"ffmpeg exit code {result.returncode}"
            skipped.append((review_id, message))
            continue

        exported.append((review_id, str(output_file), start, end, duration))

    index_path = args.output / "review_clips_index.csv"
    with index_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["review_id", "clip_path", "listen_start", "listen_end", "duration_seconds"])
        writer.writerows(exported)

    print(f"Exported clips: {len(exported)}")
    print(f"Skipped rows: {len(skipped)}")
    print(f"Output directory: {args.output.resolve()}")
    print(f"Clip index: {index_path.resolve()}")

    if skipped:
        print("\nSkipped:")
        for review_id, reason in skipped:
            print(f"  {review_id or '<no id>'}: {reason}")

    return 0 if exported else 1


if __name__ == "__main__":
    raise SystemExit(main())
