#!/usr/bin/env python3
"""Read-only WAV corpus inventory for SupraVoice.

This script reads audio metadata only. It does not modify, rename, move,
transcode, or delete source files.
Requires: pip install soundfile
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

try:
    import soundfile as sf
except ImportError:
    print("Missing dependency: soundfile. Install it with: python -m pip install soundfile", file=sys.stderr)
    raise SystemExit(2)


def duration_bucket(seconds: float) -> str:
    if seconds < 1:
        return "under_1s"
    if seconds < 3:
        return "1_to_3s"
    if seconds < 8:
        return "3_to_8s"
    if seconds < 20:
        return "8_to_20s"
    if seconds < 60:
        return "20_to_60s"
    return "60s_or_more"


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * p
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def inspect_file(path: Path, root: Path) -> dict[str, Any]:
    info = sf.info(str(path))
    stat = path.stat()
    relative = path.relative_to(root).as_posix()
    first_folder = relative.split("/", 1)[0] if "/" in relative else "[root]"
    return {
        "relative_path": relative,
        "size_bytes": stat.st_size,
        "duration_seconds": float(info.duration),
        "sample_rate": int(info.samplerate),
        "channels": int(info.channels),
        "frames": int(info.frames),
        "format": str(info.format),
        "subtype": str(info.subtype),
        "endian": str(info.endian),
        "top_level_folder": first_folder,
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a read-only inventory of a WAV corpus.")
    parser.add_argument("--source", required=True, help="Root folder containing the extracted WAV files")
    parser.add_argument("--output", required=True, help="Separate output folder; must NOT be inside the source folder")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4), help="Metadata-reading worker threads (default: up to 8)")
    parser.add_argument("--samples-per-duration-bin", type=int, default=10, help="Deterministic sample count per duration bucket")
    args = parser.parse_args()

    source = Path(args.source).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    if not source.is_dir():
        print(f"Source folder does not exist: {source}", file=sys.stderr)
        return 2
    try:
        output.relative_to(source)
    except ValueError:
        pass
    else:
        print("Safety stop: output folder must be outside the source audio folder.", file=sys.stderr)
        return 2
    if args.workers < 1:
        print("--workers must be at least 1", file=sys.stderr)
        return 2
    if args.samples_per_duration_bin < 0:
        print("--samples-per-duration-bin cannot be negative", file=sys.stderr)
        return 2

    wav_files = sorted(
        (p for p in source.rglob("*") if p.is_file() and p.suffix.lower() == ".wav"),
        key=lambda p: str(p).casefold(),
    )
    if not wav_files:
        print(f"No .wav files found under: {source}", file=sys.stderr)
        return 1

    print(f"Found {len(wav_files):,} WAV files. Reading headers/metadata only...")
    records: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    completed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(inspect_file, path, source): path for path in wav_files}
        for future in as_completed(futures):
            path = futures[future]
            completed += 1
            try:
                records.append(future.result())
            except Exception as exc:  # keep scanning even if one file is malformed
                errors.append({"relative_path": path.relative_to(source).as_posix(), "error": f"{type(exc).__name__}: {exc}"})
            if completed % 1000 == 0 or completed == len(wav_files):
                print(f"Scanned {completed:,}/{len(wav_files):,} files...")

    records.sort(key=lambda row: row["relative_path"].casefold())
    output.mkdir(parents=True, exist_ok=True)

    durations = [row["duration_seconds"] for row in records]
    total_bytes = sum(row["size_bytes"] for row in records)
    total_seconds = sum(durations)
    bucket_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    folder_stats: dict[str, dict[str, Any]] = defaultdict(lambda: {"files": 0, "duration_seconds": 0.0, "size_bytes": 0})
    for row in records:
        bucket_rows[duration_bucket(row["duration_seconds"])].append(row)
        stats = folder_stats[row["top_level_folder"]]
        stats["files"] += 1
        stats["duration_seconds"] += row["duration_seconds"]
        stats["size_bytes"] += row["size_bytes"]

    rng = random.Random(20261207)
    sample_rows: list[dict[str, Any]] = []
    for bucket in ["under_1s", "1_to_3s", "3_to_8s", "8_to_20s", "20_to_60s", "60s_or_more"]:
        group = bucket_rows.get(bucket, [])
        count = min(args.samples_per_duration_bin, len(group))
        sample_rows.extend(rng.sample(group, count) if count else [])
    sample_rows.sort(key=lambda row: row["relative_path"].casefold())

    fields = ["relative_path", "size_bytes", "duration_seconds", "sample_rate", "channels", "frames", "format", "subtype", "endian", "top_level_folder"]
    write_csv(output / "wav_inventory.csv", records, fields)
    write_csv(output / "benchmark_samples.csv", sample_rows, fields)
    write_csv(output / "unreadable_files.csv", errors, ["relative_path", "error"])

    summary = {
        "source_folder": str(source),
        "inventory_created_read_only": True,
        "wav_files_found": len(wav_files),
        "wav_files_read": len(records),
        "wav_files_with_metadata_errors": len(errors),
        "total_size_bytes": total_bytes,
        "total_size_gib": round(total_bytes / (1024 ** 3), 3),
        "total_duration_seconds": round(total_seconds, 3),
        "total_duration_hours": round(total_seconds / 3600, 3),
        "duration_seconds": {
            "min": round(min(durations), 3) if durations else None,
            "median": round(statistics.median(durations), 3) if durations else None,
            "mean": round(statistics.mean(durations), 3) if durations else None,
            "p90": round(percentile(durations, 0.90), 3) if durations else None,
            "p95": round(percentile(durations, 0.95), 3) if durations else None,
            "max": round(max(durations), 3) if durations else None,
        },
        "duration_buckets": {
            bucket: {"files": len(rows), "duration_hours": round(sum(r["duration_seconds"] for r in rows) / 3600, 3)}
            for bucket, rows in bucket_rows.items()
        },
        "sample_rates": dict(Counter(str(r["sample_rate"]) for r in records)),
        "channel_counts": dict(Counter(str(r["channels"]) for r in records)),
        "subtypes": dict(Counter(r["subtype"] for r in records)),
        "formats": dict(Counter(r["format"] for r in records)),
        "top_level_folders": {
            folder: {
                "files": stats["files"],
                "duration_hours": round(stats["duration_seconds"] / 3600, 3),
                "size_gib": round(stats["size_bytes"] / (1024 ** 3), 3),
            }
            for folder, stats in sorted(folder_stats.items())
        },
        "benchmark_sample_files": len(sample_rows),
        "notes": [
            "Only file metadata was read; audio samples were not decoded or listened to.",
            "Source WAV files were not modified, renamed, moved, or deleted.",
            "The sample list is deterministic and stratified by clip duration, not by speaker identity.",
        ],
    }
    with (output / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print("\n=== SUMMARY ===")
    print(f"WAV files:          {len(records):,} / {len(wav_files):,}")
    print(f"Metadata errors:   {len(errors):,}")
    print(f"Total size:        {total_bytes / (1024 ** 3):.2f} GiB")
    print(f"Total audio:       {total_seconds / 3600:.2f} hours")
    if durations:
        print(f"Median clip:       {statistics.median(durations):.2f} seconds")
        print(f"P95 clip:          {percentile(durations, 0.95):.2f} seconds")
        print(f"Longest clip:      {max(durations):.2f} seconds")
    print(f"Benchmark samples: {len(sample_rows)}")
    print(f"Reports saved to:  {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
