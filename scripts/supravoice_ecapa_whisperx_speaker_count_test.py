from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torchaudio


MODEL_ID = "iic/speech_ecapa-tdnn_sv_en_voxceleb_16k"
MODEL_REVISION = "v1.0.1"
CHECKPOINT_NAME = "ecapa_tdnn.bin"
SAMPLE_RATE = 16000
MIN_EMBEDDING_SECONDS = 0.50
MIN_MODEL_SECONDS = 1.50
CROP_CONTEXT_SECONDS = 0.05
BATCH_SIZE = 16


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Extract ECAPA embeddings from automatic WhisperX aligned speech segments, "
            "then cluster them without using any speaker names or reference labels."
        )
    )
    parser.add_argument("--wav", required=True)
    parser.add_argument("--whisperx-json", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--speakerlab-root",
        default=r"C:\SupraVoice_Benchmark\tools\3D-Speaker",
    )
    parser.add_argument("--model-cache", default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--oracle-speakers", type=int, default=9)
    return parser.parse_args()


def read_audio(path: Path) -> torch.Tensor:
    audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    if audio.size == 0:
        raise RuntimeError("Decoded audio is empty.")

    mono = audio.mean(axis=1)
    waveform = torch.from_numpy(mono.copy())
    if sample_rate != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(
            waveform,
            orig_freq=int(sample_rate),
            new_freq=SAMPLE_RATE,
        )
    return waveform.unsqueeze(0).contiguous()


def load_whisperx_segments(path: Path, audio_duration: float):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    records = data.get("aligned_records")
    if not isinstance(records, list) or not records:
        raise RuntimeError(
            "The WhisperX JSON must contain a non-empty 'aligned_records' list."
        )

    segments: list[dict[str, Any]] = []
    skipped_unaligned_records = 0
    skipped_invalid_parts = 0
    short_without_embedding = 0

    for record_index, record in enumerate(records):
        if not isinstance(record, dict):
            skipped_invalid_parts += 1
            continue

        aligned_parts = record.get("aligned_segments")
        if not isinstance(aligned_parts, list) or not aligned_parts:
            skipped_unaligned_records += 1
            continue

        for part_index, part in enumerate(aligned_parts):
            if not isinstance(part, dict):
                skipped_invalid_parts += 1
                continue

            try:
                start = max(0.0, float(part["start"]))
                end = min(audio_duration, float(part["end"]))
            except (KeyError, TypeError, ValueError):
                skipped_invalid_parts += 1
                continue

            duration = end - start
            if not np.isfinite(duration) or duration <= 0.0:
                skipped_invalid_parts += 1
                continue

            text = str(
                part.get("text")
                or record.get("aligned_text_input")
                or record.get("source_text")
                or ""
            ).strip()

            item = {
                "segment_index": len(segments),
                "source_segment_id": record.get("source_segment_id", record_index),
                "source_segment_index": record.get("source_segment_index", record_index),
                "aligned_part_index": part_index,
                "start": start,
                "end": end,
                "duration": duration,
                "text": text,
                "manual_review_required": bool(record.get("manual_review_required", False)),
                "words": part.get("words", []),
                "embedding_eligible": duration >= MIN_EMBEDDING_SECONDS,
            }
            if not item["embedding_eligible"]:
                short_without_embedding += 1
            segments.append(item)

    segments.sort(key=lambda item: (item["start"], item["end"]))
    for index, item in enumerate(segments):
        item["segment_index"] = index

    if len(segments) < 40:
        raise RuntimeError(
            f"Only {len(segments)} aligned speech segments were found. "
            "At least 40 are needed for this full-scene clustering experiment."
        )

    eligible_count = sum(bool(item["embedding_eligible"]) for item in segments)
    if eligible_count < 40:
        raise RuntimeError(
            f"Only {eligible_count} segments are long enough for ECAPA embeddings. "
            "At least 40 are needed for this full-scene clustering experiment."
        )

    stats = {
        "aligned_records": len(records),
        "aligned_segments": len(segments),
        "embedding_eligible_segments": eligible_count,
        "short_segments_kept_unassigned": short_without_embedding,
        "records_without_aligned_segments": skipped_unaligned_records,
        "invalid_aligned_parts_skipped": skipped_invalid_parts,
    }
    return segments, stats


def build_ecapa_and_cluster(
    speakerlab_root: Path,
    model_cache: str | None,
    device: torch.device,
):
    sys.path.insert(0, str(speakerlab_root))

    from speakerlab.utils.config import Config
    from speakerlab.utils.builder import build
    from speakerlab.utils.utils import download_model_from_modelscope, circle_pad

    model_dir = Path(
        download_model_from_modelscope(MODEL_ID, MODEL_REVISION, model_cache)
    )
    checkpoint = model_dir / CHECKPOINT_NAME
    if not checkpoint.is_file():
        raise FileNotFoundError(f"ECAPA checkpoint not found: {checkpoint}")

    conf = {
        "embedding_model": {
            "obj": "speakerlab.models.ecapa_tdnn.ECAPA_TDNN.ECAPA_TDNN",
            "args": {
                "input_size": 80,
                "lin_neurons": 192,
                "channels": [1024, 1024, 1024, 1024, 3072],
            },
        },
        "feature_extractor": {
            "obj": "speakerlab.process.processor.FBank",
            "args": {
                "n_mels": 80,
                "sample_rate": SAMPLE_RATE,
                "mean_nor": True,
            },
        },
    }
    config = Config(conf)
    feature_extractor = build("feature_extractor", config)
    embedding_model = build("embedding_model", config)
    state = torch.load(checkpoint, map_location="cpu")
    embedding_model.load_state_dict(state)
    embedding_model.eval().to(device)

    cluster_conf = {
        "cluster": {
            "obj": "speakerlab.process.cluster.CommonClustering",
            "args": {
                "cluster_type": "spectral",
                "mer_cos": None,
                "min_num_spks": 1,
                "max_num_spks": 15,
                "min_cluster_size": 1,
                "oracle_num": None,
                "pval": 0.012,
            },
        }
    }
    cluster = build("cluster", Config(cluster_conf))
    return feature_extractor, embedding_model, cluster, circle_pad


def extract_embeddings(
    segments,
    waveform,
    feature_extractor,
    embedding_model,
    circle_pad,
    device,
):
    eligible_segments = [item for item in segments if item["embedding_eligible"]]
    samples = []

    for item in eligible_segments:
        left_time = max(0.0, item["start"] - CROP_CONTEXT_SECONDS)
        right_time = min(
            waveform.shape[1] / SAMPLE_RATE,
            item["end"] + CROP_CONTEXT_SECONDS,
        )
        left = max(0, int(round(left_time * SAMPLE_RATE)))
        right = min(waveform.shape[1], int(round(right_time * SAMPLE_RATE)))
        sample = waveform[0, left:right]
        if sample.numel() == 0:
            raise RuntimeError(
                f"Empty audio crop for aligned segment {item['segment_index']}."
            )
        target_len = max(sample.numel(), int(MIN_MODEL_SECONDS * SAMPLE_RATE))
        samples.append((item, sample, target_len))

    order = sorted(range(len(samples)), key=lambda i: samples[i][2])
    embeddings = [None] * len(samples)

    with torch.inference_mode():
        for batch_start in range(0, len(order), BATCH_SIZE):
            batch_indices = order[batch_start : batch_start + BATCH_SIZE]
            batch_samples = [samples[i][1] for i in batch_indices]
            max_len = max(samples[i][2] for i in batch_indices)
            padded = [circle_pad(sample, max_len) for sample in batch_samples]
            batch_wavs = torch.stack(padded).unsqueeze(1).to(device)
            batch_features = torch.vmap(feature_extractor)(batch_wavs)
            batch_embeddings = embedding_model(batch_features).detach().cpu().numpy()

            for local_index, original_index in enumerate(batch_indices):
                embeddings[original_index] = batch_embeddings[local_index]

    return eligible_segments, np.asarray(embeddings, dtype=np.float32)


def build_result_payload(audio_path, whisperx_path, segments, eligible_segments, embeddings,
                         labels, segmentation_stats, run_name, requested_speakers):
    unique_labels = sorted(int(value) for value in np.unique(labels))
    remap = {old: new for new, old in enumerate(unique_labels)}
    label_by_segment_index = {
        item["segment_index"]: remap[int(label)]
        for item, label in zip(eligible_segments, labels)
    }

    output = {}
    audit_segments = []
    cluster_stats = {
        label: {"segments": 0, "speech_seconds": 0.0}
        for label in range(len(unique_labels))
    }

    for index, segment in enumerate(segments):
        speaker = label_by_segment_index.get(segment["segment_index"])
        start = round(float(segment["start"]), 3)
        end = round(float(segment["end"]), 3)
        duration = round(float(segment["duration"]), 3)
        key = f"{audio_path.stem}_{start:.3f}_{end:.3f}_{index:03d}"
        output[key] = {"start": start, "stop": end, "speaker": speaker}

        if speaker is not None:
            cluster_stats[speaker]["segments"] += 1
            cluster_stats[speaker]["speech_seconds"] += duration

        audit_segments.append({
            "start": start,
            "end": end,
            "speaker": speaker,
            "segment_index": segment["segment_index"],
            "source_segment_id": segment["source_segment_id"],
            "source_segment_index": segment["source_segment_index"],
            "aligned_part_index": segment["aligned_part_index"],
            "duration": duration,
            "embedding_eligible": bool(segment["embedding_eligible"]),
            "text": segment["text"],
            "manual_review_required": segment["manual_review_required"],
        })

    for item in cluster_stats.values():
        item["speech_seconds"] = round(item["speech_seconds"], 3)

    metadata = {
        "experiment": run_name,
        "engine": (
            "WhisperX aligned ASR segments + ECAPA-TDNN VoxCeleb embeddings "
            "+ Spectral clustering"
        ),
        "source_audio": str(audio_path),
        "segmentation_json": str(whisperx_path),
        "segmentation_source": (
            "automatic WhisperX aligned_records; no speaker labels or manual "
            "character transcript used"
        ),
        "embedding_model": MODEL_ID,
        "embedding_model_revision": MODEL_REVISION,
        "embedding_dimension": int(embeddings.shape[1]),
        "requested_speaker_count": requested_speakers,
        "segment_count": len(segments),
        "embedded_segment_count": len(eligible_segments),
        "unassigned_short_segment_count": segmentation_stats[
            "short_segments_kept_unassigned"
        ],
        "speaker_count": len(unique_labels),
        "speaker_labels": list(range(len(unique_labels))),
        "cluster_stats": cluster_stats,
        "segmentation_stats": segmentation_stats,
        "segments": audit_segments,
    }
    return output, metadata


def main():
    args = parse_args()
    audio_path = Path(args.wav).resolve()
    whisperx_path = Path(args.whisperx_json).resolve()
    output_prefix = Path(args.output).resolve()
    speakerlab_root = Path(args.speakerlab_root).resolve()

    for required in (audio_path, whisperx_path):
        if not required.is_file():
            raise FileNotFoundError(required)
    if not speakerlab_root.is_dir():
        raise FileNotFoundError(speakerlab_root)
    if args.oracle_speakers < 2:
        raise ValueError("--oracle-speakers must be at least 2.")

    torch.set_num_threads(max(1, args.threads))
    device = torch.device("cpu")

    print("Loading source audio...")
    waveform = read_audio(audio_path)
    audio_duration = waveform.shape[1] / SAMPLE_RATE
    print(f"Audio duration: {audio_duration:.3f} sec")

    print("Reading WhisperX aligned ASR segments...")
    segments, segmentation_stats = load_whisperx_segments(
        whisperx_path, audio_duration
    )
    eligible_count = segmentation_stats["embedding_eligible_segments"]
    print(f"Aligned speech segments: {segmentation_stats['aligned_segments']}")
    print(f"Segments eligible for ECAPA: {eligible_count}")
    print(
        "Short segments preserved without embeddings: "
        f"{segmentation_stats['short_segments_kept_unassigned']}"
    )

    print("Loading ECAPA-TDNN VoxCeleb and Spectral clustering...")
    feature_extractor, embedding_model, cluster, circle_pad = build_ecapa_and_cluster(
        speakerlab_root, args.model_cache, device
    )

    print("Extracting ECAPA embeddings once...")
    eligible_segments, embeddings = extract_embeddings(
        segments,
        waveform,
        feature_extractor,
        embedding_model,
        circle_pad,
        device,
    )
    if embeddings.ndim != 2 or embeddings.shape[0] != len(eligible_segments):
        raise RuntimeError(f"Unexpected embedding shape: {embeddings.shape}")

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    embeddings_path = output_prefix.with_name(output_prefix.name + "_embeddings.npz")
    np.savez_compressed(
        embeddings_path,
        embeddings=embeddings,
        segment_indices=np.asarray(
            [item["segment_index"] for item in eligible_segments], dtype=np.int32
        ),
        starts=np.asarray([item["start"] for item in eligible_segments], dtype=np.float64),
        ends=np.asarray([item["end"] for item in eligible_segments], dtype=np.float64),
    )
    print(f"Saved reusable embedding matrix: {embeddings_path}")

    import random

    runs = [
        ("auto", None),
        (f"oracle{args.oracle_speakers}", args.oracle_speakers),
    ]
    summary = {
        "source_audio": str(audio_path),
        "whisperx_json": str(whisperx_path),
        "embedding_model": MODEL_ID,
        "embedding_model_revision": MODEL_REVISION,
        "embedding_shape": list(embeddings.shape),
        "embedding_matrix_file": str(embeddings_path),
        "segmentation_stats": segmentation_stats,
        "runs": [],
        "important": (
            "Oracle speaker count is a diagnostic experiment only. The reference "
            "count was not used to extract embeddings and is not intended as a "
            "required production setting."
        ),
    }

    for run_name, requested_speakers in runs:
        print("\n========== CLUSTERING: " + run_name + " ==========")
        np.random.seed(20261212)
        random.seed(20261212)
        torch.manual_seed(20261212)
        labels = np.asarray(
            cluster(embeddings, speaker_num=requested_speakers), dtype=np.int64
        )
        if labels.shape[0] != len(eligible_segments):
            raise RuntimeError(
                f"{run_name}: clustering returned {labels.shape[0]} labels for "
                f"{len(eligible_segments)} embeddings."
            )

        output, metadata = build_result_payload(
            audio_path,
            whisperx_path,
            segments,
            eligible_segments,
            embeddings,
            labels,
            segmentation_stats,
            run_name,
            requested_speakers,
        )

        json_path = output_prefix.with_name(output_prefix.name + f"_{run_name}.json")
        audit_path = output_prefix.with_name(
            output_prefix.name + f"_{run_name}.audit.json"
        )
        json_path.write_text(
            json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        audit_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        actual_speakers = metadata["speaker_count"]
        cluster_counts = {
            str(k): v["segments"] for k, v in metadata["cluster_stats"].items()
        }
        print(
            "Requested speakers: "
            f"{requested_speakers if requested_speakers is not None else 'AUTO'}"
        )
        print(f"Actual clusters: {actual_speakers}")
        print(f"Cluster segment counts: {cluster_counts}")
        print(f"JSON: {json_path}")
        print(f"Audit: {audit_path}")

        summary["runs"].append({
            "name": run_name,
            "requested_speaker_count": requested_speakers,
            "actual_speaker_count": actual_speakers,
            "cluster_segment_counts": cluster_counts,
            "json": str(json_path),
            "audit": str(audit_path),
        })

    summary_path = output_prefix.with_name(output_prefix.name + "_summary.json")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n========== EXPERIMENT COMPLETE ==========")
    print(f"Embedding matrix: {embeddings.shape}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
