#!/usr/bin/env python3
"""Run a real local smoke test of the configured game-audio model stack."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from supravoice.adapters import AdapterError, create_embedding_adapter, create_word_transcript
from supravoice.media import load_source_mono_audio
from supravoice.project import ProjectConfigError, ProjectProfile, load_project_profile
from supravoice.segmentation import turns_from_words


def _version(package_name: str) -> str | None:
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def choose_embedding_interval(
    words: list[dict[str, Any]],
    *,
    pause_seconds: float,
    split_on_punctuation: bool,
    minimum_seconds: float = 0.8,
) -> tuple[float, float] | None:
    """Choose the longest sufficiently long utterance for an embedding smoke test."""
    turns = turns_from_words(words, pause_seconds, split_on_punctuation)
    candidates = [
        (float(start), float(end))
        for start, end in turns
        if float(end) - float(start) >= minimum_seconds
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda interval: interval[1] - interval[0])


def _write_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def run_runtime_check(
    profile: ProjectProfile,
    *,
    asr_start_seconds: float = 0.0,
    asr_seconds: float = 24.0,
    embedding_start: float | None = None,
    embedding_end: float | None = None,
    threads: int = 4,
) -> dict[str, Any]:
    """Load actual local media/models and execute a bounded ASR smoke test."""
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "failed",
        "project_id": profile.project_id,
        "config_path": str(profile.config_path),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "sherpa_onnx": _version("sherpa-onnx"),
        },
        "stages": {},
        "warnings": [],
        "errors": [],
    }

    try:
        if threads <= 0:
            raise ValueError("threads must be positive")
        if asr_start_seconds < 0 or asr_seconds <= 0:
            raise ValueError("ASR start must be non-negative and ASR duration must be positive")
        if (embedding_start is None) != (embedding_end is None):
            raise ValueError("provide both embedding start and end, or neither")
        if embedding_start is not None and (
            embedding_start < 0 or embedding_end is None or embedding_end <= embedding_start
        ):
            raise ValueError("embedding interval must satisfy 0 <= start < end")

        source_path = profile.source_media_path
        if not source_path.is_file():
            raise FileNotFoundError(f"Configured game-audio source does not exist: {source_path}")

        embedding_config = profile.data["speaker_embedding"]
        embedding_path = profile.embedding_model_path
        if not embedding_path.is_file():
            raise FileNotFoundError(f"Configured speaker embedding model does not exist: {embedding_path}")

        asr_config = profile.data["asr"]
        asr_backend = str(asr_config["backend"]).strip().casefold()
        asr_model_path = None
        word_path = None
        alignment_path = None

        if asr_backend == "sherpa_parakeet":
            configured_path = asr_config.get("model_path")
            if not configured_path:
                raise ValueError("asr.model_path is required for sherpa_parakeet")
            asr_model_path = profile.resolve_path(configured_path)
            required_files = (
                "encoder.int8.onnx",
                "decoder.int8.onnx",
                "joiner.int8.onnx",
                "tokens.txt",
            )
            missing = [name for name in required_files if not (asr_model_path / name).is_file()]
            if missing:
                raise FileNotFoundError(
                    "Parakeet model folder is incomplete. Missing: "
                    + ", ".join(str(asr_model_path / name) for name in missing)
                )
        elif asr_backend == "precomputed_words":
            configured_path = asr_config.get("words_path")
            if not configured_path:
                raise ValueError("asr.words_path is required for precomputed_words")
            word_path = profile.resolve_path(configured_path)
            if not word_path.is_file():
                raise FileNotFoundError(f"Precomputed word timestamps not found: {word_path}")
        elif asr_backend == "whisperx_alignment":
            configured_path = asr_config.get("alignment_path")
            if not configured_path:
                raise ValueError("asr.alignment_path is required for whisperx_alignment")
            alignment_path = profile.resolve_path(configured_path)
            if not alignment_path.is_file():
                raise FileNotFoundError(f"WhisperX alignment JSON not found: {alignment_path}")
        else:
            raise ValueError(f"Unsupported ASR backend in project profile: {asr_backend}")

        audio, audio_metadata = load_source_mono_audio(
            source_path,
            **profile.audio_loader_kwargs,
        )
        sample_rate = int(profile.data["audio"].get("sample_rate_hz", 16000))
        duration_seconds = len(audio) / float(sample_rate)
        if duration_seconds < 1.0:
            raise ValueError(f"Loaded game audio is too short for a smoke test: {duration_seconds:.3f}s")
        if asr_start_seconds >= duration_seconds:
            raise ValueError(
                f"ASR start {asr_start_seconds:.3f}s is outside the "
                f"{duration_seconds:.3f}s source audio"
            )

        asr_end_seconds = min(duration_seconds, asr_start_seconds + asr_seconds)
        start_index = int(asr_start_seconds * sample_rate)
        end_index = int(asr_end_seconds * sample_rate)
        asr_audio = np.asarray(audio[start_index:end_index], dtype=np.float32)
        if asr_audio.size == 0:
            raise ValueError("The selected ASR smoke-test interval contains no audio samples")

        report["media"] = {
            "source_file": str(source_path),
            "duration_seconds": round(duration_seconds, 3),
            "sample_rate_hz": sample_rate,
            "sample_count": int(len(audio)),
            "audio_metadata": audio_metadata,
            "asr_smoke_interval": {
                "start_seconds": round(asr_start_seconds, 3),
                "end_seconds": round(asr_end_seconds, 3),
            },
        }
        report["stages"]["media"] = {"status": "passed"}

        asr_chunking = asr_config.get("chunking", {})
        transcript = create_word_transcript(
            asr_backend,
            audio=asr_audio,
            sample_rate=sample_rate,
            words_path=word_path,
            alignment_path=alignment_path,
            model_path=asr_model_path,
            language=profile.source_language,
            num_threads=threads,
            chunk_min_seconds=float(asr_chunking.get("min_seconds", 18.0)),
            chunk_max_seconds=float(asr_chunking.get("max_seconds", 28.0)),
            token_duration_seconds=float(asr_chunking.get("token_duration_seconds", 0.16)),
            model_id=asr_config.get("model_id"),
            revision=asr_config.get("revision"),
        )
        word_records = transcript.to_mappings()
        word_preview = [str(item.get("word", item.get("text", ""))) for item in word_records[:20]]
        report["asr"] = {
            "backend": transcript.model.backend,
            "model_id": transcript.model.model_id,
            "revision": transcript.model.revision,
            "source_kind": transcript.source_kind,
            "timing_quality": transcript.timing_quality,
            "word_count": len(word_records),
            "preview": " ".join(word_preview),
            "metadata": dict(transcript.metadata),
        }
        report["stages"]["asr"] = {
            "status": "passed",
            "note": None if word_records else "The adapter ran successfully but returned no words in this interval.",
        }
        if not word_records:
            report["warnings"].append(
                "ASR returned zero words. The selected interval may contain silence, music, or non-speech audio."
            )

        embedding_adapter = create_embedding_adapter(
            str(embedding_config["backend"]),
            model_path=embedding_path,
            num_threads=threads,
            sample_rate=sample_rate,
            model_id=embedding_config.get("model_id"),
            revision=embedding_config.get("revision"),
        )
        embedding_report: dict[str, Any] = {
            "backend": embedding_adapter.model.backend,
            "model_id": embedding_adapter.model.model_id,
            "revision": embedding_adapter.model.revision,
            "model_path": str(embedding_path),
            "model_size_bytes": embedding_path.stat().st_size,
            "expected_dimension": int(embedding_config["dimension"]),
            "inference_status": "skipped",
        }

        selected_interval: tuple[float, float] | None
        if embedding_start is not None and embedding_end is not None:
            selected_interval = (float(embedding_start), float(embedding_end))
            interval_source = "manual"
        else:
            selected_interval = choose_embedding_interval(
                word_records,
                pause_seconds=float(profile.data["diarization"]["segmentation"].get("pause_seconds", 0.3)),
                split_on_punctuation=bool(
                    profile.data["diarization"]["segmentation"].get("split_on_punctuation", True)
                ),
                minimum_seconds=max(
                    0.8,
                    float(profile.data["diarization"]["segmentation"].get("min_turn_seconds", 0.3)),
                ),
            )
            interval_source = "asr_turn"

            if selected_interval is not None and asr_backend == "sherpa_parakeet":
                selected_interval = (
                    selected_interval[0] + asr_start_seconds,
                    selected_interval[1] + asr_start_seconds,
                )

        if selected_interval is None:
            report["warnings"].append(
                "Speaker embedding model loaded, but no speech interval of at least 0.8s was found. "
                "Pass --embedding-start and --embedding-end to test embedding inference on a known dialogue interval."
            )
        else:
            interval_start, interval_end = selected_interval
            if interval_start < 0 or interval_end > duration_seconds:
                raise ValueError(
                    f"Embedding interval [{interval_start:.3f}, {interval_end:.3f}] is outside "
                    f"the {duration_seconds:.3f}s source audio"
                )
            vector = embedding_adapter.embed(
                np.asarray(audio, dtype=np.float32),
                interval_start,
                interval_end,
                sample_rate=sample_rate,
            )
            vector = np.asarray(vector, dtype=np.float64).reshape(-1)
            norm = float(np.linalg.norm(vector))
            expected_dimension = int(embedding_config["dimension"])
            if vector.size != expected_dimension:
                raise ValueError(
                    f"Speaker embedding dimension mismatch: configured {expected_dimension}, "
                    f"model returned {vector.size}"
                )
            if not np.isfinite(vector).all() or not np.isclose(norm, 1.0, atol=1e-4):
                raise ValueError(f"Speaker embedding is not a finite L2-normalized vector (norm={norm})")
            embedding_report.update({
                "inference_status": "passed",
                "interval_source": interval_source,
                "interval_start_seconds": round(interval_start, 3),
                "interval_end_seconds": round(interval_end, 3),
                "dimension": int(vector.size),
                "l2_norm": norm,
            })

        report["embedding"] = embedding_report
        report["stages"]["speaker_embedding"] = {
            "status": "passed" if embedding_report["inference_status"] == "passed" else "loaded_only"
        }

        if report["warnings"]:
            report["status"] = "passed_with_warnings"
        else:
            report["status"] = "passed"
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        report["status"] = "failed"

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="path to the game project JSON profile")
    parser.add_argument("--asr-start-seconds", type=float, default=0.0, help="start of bounded ASR test interval")
    parser.add_argument("--asr-seconds", type=float, default=24.0, help="maximum duration transcribed by the smoke test")
    parser.add_argument("--embedding-start", type=float, help="optional known dialogue interval start on the source-media timeline")
    parser.add_argument("--embedding-end", type=float, help="optional known dialogue interval end on the source-media timeline")
    parser.add_argument("--threads", type=int, default=4, help="Sherpa inference threads")
    parser.add_argument("--report", type=Path, help="report JSON path; defaults to output_dir/runtime_check.json")
    args = parser.parse_args()

    try:
        profile = load_project_profile(args.config)
    except ProjectConfigError as exc:
        print(f"Invalid project profile: {exc}", file=sys.stderr)
        return 2

    report = run_runtime_check(
        profile,
        asr_start_seconds=args.asr_start_seconds,
        asr_seconds=args.asr_seconds,
        embedding_start=args.embedding_start,
        embedding_end=args.embedding_end,
        threads=args.threads,
    )
    report_path = args.report or (profile.output_dir / "runtime_check.json")
    try:
        _write_report(report, report_path)
    except OSError as exc:
        print(f"Could not write runtime report: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    print(f"\nRuntime report: {report_path}")
    return 0 if report["status"] in {"passed", "passed_with_warnings"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
