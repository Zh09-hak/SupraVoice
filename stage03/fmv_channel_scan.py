#!/usr/bin/env python3
"""Read-only, block-wise channel analysis for FMV WAV files.

The script never writes to or modifies source audio. It produces CSV/JSON reports
with per-channel signal statistics so channel roles can be checked across the
whole FMV corpus.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    import numpy as np
    import soundfile as sf
except ImportError as exc:
    raise SystemExit(
        "Missing dependency. Activate the SupraVoice venv and run: "
        "python -m pip install numpy soundfile"
    ) from exc


def dbfs(value: float) -> float:
    if value <= 0.0:
        return -120.0
    return max(-120.0, 20.0 * math.log10(value))


def analyse_file(path: Path, source_root: Path, block_seconds: float,
                 threshold_dbfs: float) -> list[dict]:
    threshold = 10.0 ** (threshold_dbfs / 20.0)
    rows: list[dict] = []

    with sf.SoundFile(str(path), mode="r") as audio:
        samplerate = int(audio.samplerate)
        channels = int(audio.channels)
        frames_total = int(len(audio))
        duration = frames_total / samplerate if samplerate else 0.0
        block_frames = max(1, int(samplerate * block_seconds))

        sum_squares = np.zeros(channels, dtype=np.float64)
        peak = np.zeros(channels, dtype=np.float64)
        above_threshold = np.zeros(channels, dtype=np.int64)
        frames_read = 0

        while True:
            block = audio.read(block_frames, dtype="float32", always_2d=True)
            if block.size == 0:
                break
            abs_block = np.abs(block)
            sum_squares += np.square(block, dtype=np.float64).sum(axis=0)
            peak = np.maximum(peak, abs_block.max(axis=0))
            above_threshold += np.count_nonzero(abs_block > threshold, axis=0)
            frames_read += block.shape[0]

        denom = max(1, frames_read)
        rms = np.sqrt(sum_squares / denom)
        relative = str(path.relative_to(source_root))

        for idx in range(channels):
            rows.append({
                "relative_path": relative,
                "duration_seconds": round(duration, 6),
                "sample_rate": samplerate,
                "channels": channels,
                "channel_number": idx + 1,
                "rms_dbfs": round(dbfs(float(rms[idx])), 3),
                "peak_dbfs": round(dbfs(float(peak[idx])), 3),
                "fraction_samples_above_threshold": round(
                    int(above_threshold[idx]) / denom, 6
                ),
                "threshold_dbfs": threshold_dbfs,
                "frames_read": frames_read,
            })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read-only channel scan for all fmv_*.wav files."
    )
    parser.add_argument("--source", required=True, type=Path,
                        help="Root folder containing the FMV WAV files")
    parser.add_argument("--output", required=True, type=Path,
                        help="Output folder; must be outside the source folder")
    parser.add_argument("--pattern", default="fmv_*.wav",
                        help="Recursive filename pattern (default: fmv_*.wav)")
    parser.add_argument("--block-seconds", type=float, default=10.0,
                        help="Audio read block size in seconds (default: 10)")
    parser.add_argument("--threshold-dbfs", type=float, default=-40.0,
                        help="Active-sample threshold (default: -40 dBFS)")
    parser.add_argument("--max-files", type=int, default=0,
                        help="Optional limit for a small smoke test; 0 means all")
    args = parser.parse_args()

    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not source.is_dir():
        raise SystemExit(f"Source folder does not exist: {source}")
    if output == source or source in output.parents:
        raise SystemExit("Output folder must be outside the source audio folder.")
    if args.block_seconds <= 0:
        raise SystemExit("--block-seconds must be positive")

    files = sorted(p for p in source.rglob(args.pattern) if p.is_file())
    if args.max_files > 0:
        files = files[:args.max_files]
    if not files:
        raise SystemExit(f"No files matched {args.pattern!r} under {source}")

    output.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    errors: list[dict] = []
    layout_counts: Counter[str] = Counter()
    file_count = 0

    print(f"Found {len(files)} files. Starting read-only analysis...", flush=True)
    for i, path in enumerate(files, start=1):
        try:
            rows = analyse_file(path, source, args.block_seconds,
                                args.threshold_dbfs)
            all_rows.extend(rows)
            channels = rows[0]["channels"] if rows else 0
            layout_counts[str(channels)] += 1
            file_count += 1
        except Exception as exc:  # keep scanning after a damaged file
            errors.append({"relative_path": str(path), "error": repr(exc)})
        if i % 10 == 0 or i == len(files):
            print(f"[{i}/{len(files)}] files analysed", flush=True)

    metrics_path = output / "fmv_channel_metrics.csv"
    fieldnames = [
        "relative_path", "duration_seconds", "sample_rate", "channels",
        "channel_number", "rms_dbfs", "peak_dbfs",
        "fraction_samples_above_threshold", "threshold_dbfs", "frames_read",
    ]
    with metrics_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in all_rows:
        grouped[int(row["channel_number"])].append(row)

    summary_rows = []
    for channel_number, entries in sorted(grouped.items()):
        rms_values = np.array([e["rms_dbfs"] for e in entries], dtype=float)
        active_values = np.array(
            [e["fraction_samples_above_threshold"] for e in entries], dtype=float
        )
        summary_rows.append({
            "channel_number": channel_number,
            "files_present": len(entries),
            "median_rms_dbfs": round(float(np.median(rms_values)), 3),
            "mean_rms_dbfs": round(float(np.mean(rms_values)), 3),
            "median_active_fraction": round(float(np.median(active_values)), 6),
            "files_with_active_fraction_over_0_05": int(
                np.count_nonzero(active_values > 0.05)
            ),
        })

    summary_csv = output / "fmv_channel_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()) if summary_rows else [])
        if summary_rows:
            writer.writeheader()
            writer.writerows(summary_rows)

    if errors:
        with (output / "fmv_scan_errors.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as f:
            writer = csv.DictWriter(f, fieldnames=["relative_path", "error"])
            writer.writeheader()
            writer.writerows(errors)

    report = {
        "source_folder": str(source),
        "output_folder": str(output),
        "pattern": args.pattern,
        "files_found": len(files),
        "files_analysed": file_count,
        "files_with_errors": len(errors),
        "channel_layout_file_counts": dict(layout_counts),
        "threshold_dbfs": args.threshold_dbfs,
        "block_seconds": args.block_seconds,
        "read_only": True,
        "outputs": [metrics_path.name, summary_csv.name]
                      + (["fmv_scan_errors.csv"] if errors else []),
        "channel_summary": summary_rows,
    }
    with (output / "fmv_channel_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\nDone.")
    print(f"Analysed: {file_count}; errors: {len(errors)}")
    print(f"Reports: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
