#!/usr/bin/env python3
"""Export listenable, project-configured audio samples for manual speaker review.

    python scripts/supravoice_export_speaker_review.py --config project.json \
        --input output/game_scene_001_dub_script.csv

The default output is written under the project's work/ directory and is ignored
by Git. Each group receives up to N representative, non-adjacent WAV samples.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import soundfile as sf

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from supravoice.media import MediaInputError, load_source_mono_audio
from supravoice.project import ProjectConfigError, ProjectProfile, load_project_profile


REQUIRED_COLUMNS = {"line_id", "start", "end", "group"}


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().casefold() in {"1", "true", "yes", "y"}


def read_dialogue_rows(path: str | Path) -> list[dict[str, Any]]:
    """Read and validate the minimum stable columns from a dialogue export."""
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Dialogue CSV not found: {source}")

    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS.difference(reader.fieldnames or [])
        if missing:
            raise ValueError("Dialogue CSV is missing required columns: " + ", ".join(sorted(missing)))

        for line_number, row in enumerate(reader, start=2):
            line_id = str(row.get("line_id") or "").strip()
            group = str(row.get("group") or "").strip()
            if not line_id:
                raise ValueError(f"Blank line_id at CSV line {line_number}")
            if line_id in seen_ids:
                raise ValueError(f"Duplicate line_id in dialogue CSV: {line_id}")
            seen_ids.add(line_id)
            if not group:
                raise ValueError(f"Blank group for {line_id} at CSV line {line_number}")

            try:
                start = float(row.get("start", ""))
                end = float(row.get("end", ""))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid start/end timestamps for {line_id}") from exc
            if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
                raise ValueError(f"Invalid interval for {line_id}: {start}..{end}")

            rows.append({
                "line_id": line_id,
                "group": group,
                "start": start,
                "end": end,
                "duration": end - start,
                "text": str(row.get("text") or ""),
                "character": str(row.get("character") or "").strip(),
                "speaker_id": str(row.get("speaker_id") or "").strip(),
                "low_confidence": _as_bool(row.get("low_confidence")),
            })

    if not rows:
        raise ValueError("Dialogue CSV contains no data rows")
    return rows


def select_review_samples(
    rows: Iterable[Mapping[str, Any]],
    *,
    samples_per_group: int = 3,
    minimum_spacing_seconds: float = 1.5,
) -> list[dict[str, Any]]:
    """Select long, temporally separated examples for each diarization group."""
    if samples_per_group <= 0:
        raise ValueError("samples_per_group must be positive")
    if not math.isfinite(minimum_spacing_seconds) or minimum_spacing_seconds < 0:
        raise ValueError("minimum_spacing_seconds must be finite and non-negative")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for raw in rows:
        group = str(raw.get("group") or "").strip()
        if not group:
            raise ValueError("Review rows must contain a non-empty group")
        try:
            start = float(raw["start"])
            end = float(raw["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid review interval for {raw.get('line_id', '<unknown>')}") from exc
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            raise ValueError(f"Invalid review interval: {start}..{end}")
        record = dict(raw)
        record.update(start=start, end=end, duration=end - start)
        grouped[group].append(record)

    plans: list[dict[str, Any]] = []
    for group in sorted(grouped):
        turns = grouped[group]
        selected: list[dict[str, Any]] = []
        ordered = sorted(
            turns,
            key=lambda item: (
                -float(item["duration"]),
                float(item["start"]),
                str(item.get("line_id", "")),
            ),
        )
        for candidate in ordered:
            separated = all(
                float(candidate["start"]) >= float(existing["end"]) + minimum_spacing_seconds
                or float(existing["start"]) >= float(candidate["end"]) + minimum_spacing_seconds
                for existing in selected
            )
            if separated:
                selected.append(candidate)
            if len(selected) >= samples_per_group:
                break

        selected.sort(key=lambda item: (float(item["start"]), str(item.get("line_id", ""))))
        labels = sorted({
            str(turn.get("character") or "").strip()
            for turn in turns
            if str(turn.get("character") or "").strip()
        })
        plans.append({
            "group": group,
            "turn_count": len(turns),
            "total_speech_seconds": sum(float(turn["duration"]) for turn in turns),
            "existing_character_labels": labels,
            "samples": selected,
        })
    return plans


def _safe_component(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return safe[:80] or "item"


def export_speaker_review(
    profile: ProjectProfile,
    input_csv: str | Path,
    output_dir: str | Path,
    *,
    samples_per_group: int = 3,
    minimum_spacing_seconds: float = 1.5,
    padding_before_seconds: float = 0.3,
    padding_after_seconds: float = 0.3,
    review_sample_rate_hz: int = 48000,
) -> dict[str, Any]:
    """Decode the configured source and write group clips plus editable review CSVs."""
    if not math.isfinite(padding_before_seconds) or padding_before_seconds < 0:
        raise ValueError("padding_before_seconds must be finite and non-negative")
    if not math.isfinite(padding_after_seconds) or padding_after_seconds < 0:
        raise ValueError("padding_after_seconds must be finite and non-negative")
    if review_sample_rate_hz <= 0:
        raise ValueError("review_sample_rate_hz must be positive")

    input_path = Path(input_csv).expanduser()
    if not input_path.is_absolute():
        input_path = profile.resolve_path(input_path)
    rows = read_dialogue_rows(input_path)
    plans = select_review_samples(
        rows,
        samples_per_group=samples_per_group,
        minimum_spacing_seconds=minimum_spacing_seconds,
    )

    loader_kwargs = dict(profile.audio_loader_kwargs)
    loader_kwargs["target_sample_rate"] = review_sample_rate_hz
    audio, audio_metadata = load_source_mono_audio(profile.source_media_path, **loader_kwargs)
    sample_rate = int(review_sample_rate_hz)
    audio_duration = len(audio) / float(sample_rate)
    timeline_offset = float(audio_metadata.get("timeline_offset_seconds", 0.0))
    if not math.isfinite(timeline_offset):
        raise ValueError("Source audio timeline offset is not finite")

    destination = Path(output_dir).expanduser()
    if not destination.is_absolute():
        destination = profile.resolve_path(destination)
    clips_root = destination / "clips"
    clips_root.mkdir(parents=True, exist_ok=True)

    sample_rows: list[dict[str, Any]] = []
    group_rows: list[dict[str, Any]] = []
    total_clip_count = 0

    for group_index, plan in enumerate(plans, start=1):
        group_name = str(plan["group"])
        group_folder = clips_root / f"{group_index:02d}_{_safe_component(group_name)}"
        group_folder.mkdir(parents=True, exist_ok=True)
        clip_files: list[str] = []
        sample_line_ids: list[str] = []

        for sample_index, turn in enumerate(plan["samples"], start=1):
            source_start = float(turn["start"])
            source_end = float(turn["end"])
            audio_start = source_start - timeline_offset
            audio_end = source_end - timeline_offset
            if audio_end <= 0 or audio_start >= audio_duration:
                raise ValueError(
                    f"{turn['line_id']} ({source_start:.3f}-{source_end:.3f}s) "
                    "does not overlap the decoded source audio timeline"
                )

            clip_start = max(0.0, audio_start - padding_before_seconds)
            clip_end = min(audio_duration, audio_end + padding_after_seconds)
            start_index = max(0, int(math.floor(clip_start * sample_rate)))
            end_index = min(len(audio), int(math.ceil(clip_end * sample_rate)))
            if end_index <= start_index:
                raise ValueError(f"Clip for {turn['line_id']} contains no audio samples")

            line_slug = _safe_component(str(turn.get("line_id") or f"line_{sample_index}"))
            filename = f"{sample_index:02d}_{line_slug}.wav"
            clip_path = group_folder / filename
            sf.write(
                str(clip_path),
                np.asarray(audio[start_index:end_index], dtype=np.float32),
                sample_rate,
                subtype="PCM_16",
            )
            relative_clip = clip_path.relative_to(destination).as_posix()
            clip_files.append(relative_clip)
            sample_line_ids.append(str(turn.get("line_id") or ""))
            sample_rows.append({
                "group": group_name,
                "sample_index": sample_index,
                "line_id": turn.get("line_id", ""),
                "start": f"{source_start:.3f}",
                "end": f"{source_end:.3f}",
                "duration_seconds": f"{source_end - source_start:.3f}",
                "low_confidence": int(bool(turn.get("low_confidence", False))),
                "text": turn.get("text", ""),
                "clip_file": relative_clip,
            })
            total_clip_count += 1

        group_rows.append({
            "group": group_name,
            "turn_count": plan["turn_count"],
            "total_speech_seconds": f"{plan['total_speech_seconds']:.3f}",
            "existing_character_labels": "; ".join(plan["existing_character_labels"]),
            "samples_selected": len(clip_files),
            "sample_clip_files": "; ".join(clip_files),
            "sample_line_ids": "; ".join(sample_line_ids),
            "canonical_speaker_id": "",
            "display_name": "",
            "merge_with_groups": "",
            "review_status": "pending",
        })

    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "samples.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "group", "sample_index", "line_id", "start", "end",
            "duration_seconds", "low_confidence", "text", "clip_file",
        ])
        writer.writeheader()
        writer.writerows(sample_rows)

    with (destination / "review.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "group", "turn_count", "total_speech_seconds", "existing_character_labels",
            "samples_selected", "sample_clip_files", "sample_line_ids",
            "canonical_speaker_id", "display_name", "merge_with_groups", "review_status",
        ])
        writer.writeheader()
        writer.writerows(group_rows)

    report = {
        "schema_version": 1,
        "project_id": profile.project_id,
        "source_asset": str(profile.data["media"]["source_file"]),
        "input_dialogue_csv": input_path.name,
        "source_audio_duration_seconds": round(audio_duration, 3),
        "review_sample_rate_hz": sample_rate,
        "timeline_offset_seconds": timeline_offset,
        "group_count": len(group_rows),
        "clip_count": total_clip_count,
        "samples_per_group_limit": samples_per_group,
        "padding_before_seconds": padding_before_seconds,
        "padding_after_seconds": padding_after_seconds,
    }
    (destination / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        **report,
        "output_dir": str(destination),
        "review_csv": str(destination / "review.csv"),
        "samples_csv": str(destination / "samples.csv"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="game project JSON profile")
    parser.add_argument("--input", required=True, type=Path, help="dialogue CSV generated by supravoice_dub_script.py")
    parser.add_argument("--out", type=Path, help="output directory (defaults to work/speaker_review/<input-stem>)")
    parser.add_argument("--samples-per-group", type=int, default=3)
    parser.add_argument("--minimum-spacing-seconds", type=float, default=1.5)
    parser.add_argument("--padding-before-seconds", type=float, default=0.3)
    parser.add_argument("--padding-after-seconds", type=float, default=0.3)
    parser.add_argument("--review-sample-rate-hz", type=int, default=48000)
    args = parser.parse_args()

    try:
        profile = load_project_profile(args.config)
        destination = args.out or (
            profile.work_dir / "speaker_review" / Path(args.input).stem
        )
        report = export_speaker_review(
            profile,
            args.input,
            destination,
            samples_per_group=args.samples_per_group,
            minimum_spacing_seconds=args.minimum_spacing_seconds,
            padding_before_seconds=args.padding_before_seconds,
            padding_after_seconds=args.padding_after_seconds,
            review_sample_rate_hz=args.review_sample_rate_hz,
        )
    except (ProjectConfigError, MediaInputError, OSError, ValueError) as exc:
        print(f"Speaker review export failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"Created {report['clip_count']} review clips for {report['group_count']} groups.\n"
        f"Review sheet: {report['review_csv']}\n"
        f"Sample index: {report['samples_csv']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
