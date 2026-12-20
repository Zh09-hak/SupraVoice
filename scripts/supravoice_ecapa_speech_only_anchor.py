from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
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
BATCH_SIZE = 1  # Native-duration inference: do not circle-pad short utterances.

VOCALIZATION_WORDS = (
    "grunt", "sniff", "sigh", "laugh", "chuckle", "gasp", "breath",
    "cough", "groan", "scream", "sob", "cry", "pant", "wheeze",
)
SOUND_EVENT_WORDS = (
    "gunshot", "knock", "footstep", "explosion", "impact", "crash",
    "door", "glass", "music", "sound effect", "vehicle", "engine",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Speech-only ECAPA anchor diarization. WhisperX aligned parts are first "
            "reassembled into utterances within each source ASR record. Explicit "
            "non-speech event annotations are excluded from speaker embeddings. "
            "Long utterances form speaker clusters; shorter utterances are matched "
            "against those clusters using conservative, internally calibrated thresholds."
        )
    )
    parser.add_argument("--wav", required=True)
    parser.add_argument("--whisperx-json", required=True)
    parser.add_argument("--output", required=True, help="Output JSON path/prefix.")
    parser.add_argument(
        "--speakerlab-root",
        default=r"C:\SupraVoice_Benchmark\tools\3D-Speaker",
    )
    parser.add_argument("--model-cache", default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--anchor-min-seconds", type=float, default=1.50)
    parser.add_argument("--candidate-min-seconds", type=float, default=0.75)
    parser.add_argument("--max-part-gap", type=float, default=0.60)
    parser.add_argument("--context-seconds", type=float, default=0.02)
    parser.add_argument("--min-prototype-size", type=int, default=2)
    parser.add_argument("--min-calibration-points", type=int, default=8)
    parser.add_argument("--fallback-min-cosine", type=float, default=0.55)
    parser.add_argument("--fallback-min-margin", type=float, default=0.05)
    parser.add_argument("--calibration-quantile", type=float, default=25.0)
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


def classify_text(text: str) -> str:
    """Conservatively classify only explicit editorial event annotations."""
    value = (text or "").strip()
    if not value:
        return "speech"

    # Dash-only placeholders occur in this transcript and are not speaker speech.
    if re.fullmatch(r"[-–—\s]+", value):
        return "unclassified_event"

    match = re.fullmatch(r"\*\s*(.*?)\s*\*", value)
    if not match:
        return "speech"

    label = match.group(1).strip().lower()
    if any(word in label for word in VOCALIZATION_WORDS):
        return "non_speech_vocalization"
    if any(word in label for word in SOUND_EVENT_WORDS):
        return "sound_event"
    return "unknown_annotated_event"


def _valid_time(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def load_utterances(path: Path, audio_duration: float, max_part_gap: float):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    records = data.get("aligned_records")
    if not isinstance(records, list) or not records:
        raise RuntimeError(
            "The WhisperX JSON must contain a non-empty 'aligned_records' list."
        )

    utterances: list[dict[str, Any]] = []
    skipped_unaligned_records = 0
    skipped_invalid_parts = 0
    merged_part_count = 0

    for record_index, record in enumerate(records):
        if not isinstance(record, dict):
            skipped_invalid_parts += 1
            continue

        aligned_parts = record.get("aligned_segments")
        if not isinstance(aligned_parts, list) or not aligned_parts:
            skipped_unaligned_records += 1
            continue

        parsed_parts = []
        for part_index, part in enumerate(aligned_parts):
            if not isinstance(part, dict):
                skipped_invalid_parts += 1
                continue
            if not _valid_time(part.get("start")) or not _valid_time(part.get("end")):
                skipped_invalid_parts += 1
                continue

            start = max(0.0, float(part["start"]))
            end = min(audio_duration, float(part["end"]))
            if end <= start:
                skipped_invalid_parts += 1
                continue

            text = str(part.get("text") or "").strip()
            parsed_parts.append({
                "start": start,
                "end": end,
                "text": text,
                "part_index": part_index,
                "event_type": classify_text(text),
            })

        if not parsed_parts:
            continue

        parsed_parts.sort(key=lambda item: (item["start"], item["end"]))

        # Reassemble adjacent aligned_parts from the same original WhisperX ASR
        # record. This avoids treating a 0.3-0.5 s phrase fragment as a separate
        # voice sample when it was transcribed as part of one original utterance.
        current: list[dict[str, Any]] = []
        groups: list[list[dict[str, Any]]] = []
        for part in parsed_parts:
            if not current:
                current = [part]
                continue

            previous = current[-1]
            gap = part["start"] - previous["end"]
            same_type = part["event_type"] == current[0]["event_type"]
            if same_type and gap <= max_part_gap:
                current.append(part)
            else:
                groups.append(current)
                current = [part]
        if current:
            groups.append(current)

        for group in groups:
            start = min(item["start"] for item in group)
            end = max(item["end"] for item in group)
            texts = [item["text"] for item in group if item["text"]]
            text = " ".join(texts).strip()
            event_types = {item["event_type"] for item in group}
            event_type = next(iter(event_types)) if len(event_types) == 1 else "speech"

            if len(group) > 1:
                merged_part_count += len(group) - 1

            utterances.append({
                "segment_index": -1,
                "source_segment_id": record.get("source_segment_id", record_index),
                "source_segment_index": record.get("source_segment_index", record_index),
                "source_start": record.get("source_start"),
                "source_end": record.get("source_end"),
                "aligned_part_indices": [item["part_index"] for item in group],
                "start": start,
                "end": end,
                "duration": end - start,
                "text": text or str(record.get("aligned_text_input") or record.get("source_text") or "").strip(),
                "segment_type": event_type,
                "manual_review_required": bool(record.get("manual_review_required", False)),
            })

    utterances.sort(key=lambda item: (item["start"], item["end"]))
    for index, item in enumerate(utterances):
        item["segment_index"] = index

    if not utterances:
        raise RuntimeError("No valid aligned utterances were found.")

    event_counts: dict[str, int] = defaultdict(int)
    for item in utterances:
        event_counts[item["segment_type"]] += 1

    stats = {
        "aligned_records": len(records),
        "reassembled_utterances": len(utterances),
        "aligned_parts_merged_away": merged_part_count,
        "records_without_aligned_segments": skipped_unaligned_records,
        "invalid_aligned_parts_skipped": skipped_invalid_parts,
        "segment_type_counts": dict(sorted(event_counts.items())),
    }
    return utterances, stats


def build_models(
    speakerlab_root: Path,
    model_cache: str | None,
    device: torch.device,
):
    sys.path.insert(0, str(speakerlab_root))

    from speakerlab.utils.config import Config
    from speakerlab.utils.builder import build
    from speakerlab.utils.utils import download_model_from_modelscope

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
    return feature_extractor, embedding_model, cluster


def extract_one_embedding(
    waveform: torch.Tensor,
    item: dict[str, Any],
    feature_extractor,
    embedding_model,
    device: torch.device,
    context_seconds: float,
) -> np.ndarray:
    audio_duration = waveform.shape[1] / SAMPLE_RATE
    left_time = max(0.0, item["start"] - context_seconds)
    right_time = min(audio_duration, item["end"] + context_seconds)
    left = max(0, int(round(left_time * SAMPLE_RATE)))
    right = min(waveform.shape[1], int(round(right_time * SAMPLE_RATE)))
    sample = waveform[0, left:right]

    if sample.numel() == 0:
        raise RuntimeError(
            f"Empty waveform crop for segment {item['segment_index']} ({item['start']:.3f}-{item['end']:.3f})."
        )

    # B=1 means the model sees this utterance at its native duration.
    # No circle padding / repetition / artificial silence is applied.
    batch_wav = sample.unsqueeze(0).unsqueeze(0).to(device)
    with torch.inference_mode():
        features = torch.vmap(feature_extractor)(batch_wav)
        embedding = embedding_model(features).detach().cpu().numpy()[0]
    return np.asarray(embedding, dtype=np.float32)


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def build_prototypes(
    anchor_embeddings: np.ndarray,
    anchor_labels: np.ndarray,
    min_prototype_size: int,
):
    normalized = l2_normalize(anchor_embeddings)
    labels = sorted(int(x) for x in np.unique(anchor_labels) if int(x) >= 0)
    prototypes: dict[int, np.ndarray] = {}
    members: dict[int, list[int]] = {}

    for label in labels:
        indices = np.where(anchor_labels == label)[0].tolist()
        members[label] = indices
        if len(indices) < min_prototype_size:
            continue
        centroid = normalized[indices].mean(axis=0, keepdims=True)
        prototypes[label] = l2_normalize(centroid)[0]

    return normalized, prototypes, members


def calibrate_assignment_thresholds(
    normalized_anchor_embeddings: np.ndarray,
    anchor_labels: np.ndarray,
    prototypes: dict[int, np.ndarray],
    members: dict[int, list[int]],
    min_points: int,
    quantile: float,
    fallback_cosine: float,
    fallback_margin: float,
):
    own_scores: list[float] = []
    margin_scores: list[float] = []

    for index, label_value in enumerate(anchor_labels):
        label = int(label_value)
        group = members.get(label, [])
        if len(group) < 2 or label not in prototypes:
            continue

        other_indices = [j for j in group if j != index]
        own_centroid = normalized_anchor_embeddings[other_indices].mean(axis=0)
        own_centroid = own_centroid / max(float(np.linalg.norm(own_centroid)), 1e-12)
        own_score = float(np.dot(normalized_anchor_embeddings[index], own_centroid))

        competing_scores = [
            float(np.dot(normalized_anchor_embeddings[index], centroid))
            for other_label, centroid in prototypes.items()
            if other_label != label
        ]
        other_score = max(competing_scores) if competing_scores else -1.0

        own_scores.append(own_score)
        margin_scores.append(own_score - other_score)

    if len(own_scores) >= min_points:
        cosine_threshold = float(np.percentile(own_scores, quantile))
        margin_threshold = float(np.percentile(margin_scores, quantile))
        # Avoid thresholds that become permissive simply because the anchor
        # clusters overlap badly. Zero/near-zero margins are not reliable IDs.
        cosine_threshold = max(fallback_cosine, cosine_threshold)
        margin_threshold = max(fallback_margin, margin_threshold)
        source = f"leave-one-out anchor calibration, q{quantile:g}, floor-clamped"
    else:
        cosine_threshold = fallback_cosine
        margin_threshold = fallback_margin
        source = "fallback thresholds; not enough leave-one-out anchor points"

    calibration = {
        "calibration_points": len(own_scores),
        "own_cluster_similarity_min": round(min(own_scores), 4) if own_scores else None,
        "own_cluster_similarity_median": round(float(np.median(own_scores)), 4) if own_scores else None,
        "own_cluster_similarity_max": round(max(own_scores), 4) if own_scores else None,
        "own_vs_other_margin_median": round(float(np.median(margin_scores)), 4) if margin_scores else None,
        "quantile": quantile,
        "threshold_source": source,
        "min_cosine": round(cosine_threshold, 4),
        "min_margin": round(margin_threshold, 4),
        "warning": (
            "These thresholds are internal unsupervised diagnostics, not validated "
            "speaker-recognition accuracy guarantees."
        ),
    }
    return cosine_threshold, margin_threshold, calibration


def main():
    args = parse_args()
    if args.anchor_min_seconds <= 0 or args.candidate_min_seconds <= 0:
        raise ValueError("Anchor and candidate duration thresholds must be positive.")
    if args.candidate_min_seconds >= args.anchor_min_seconds:
        raise ValueError("candidate-min-seconds must be smaller than anchor-min-seconds.")
    if args.max_part_gap < 0 or args.context_seconds < 0:
        raise ValueError("Gap and context values cannot be negative.")
    if not (0.0 <= args.calibration_quantile <= 100.0):
        raise ValueError("calibration-quantile must be between 0 and 100.")

    audio_path = Path(args.wav).resolve()
    whisperx_path = Path(args.whisperx_json).resolve()
    output_path = Path(args.output).resolve()
    speakerlab_root = Path(args.speakerlab_root).resolve()

    for required in (audio_path, whisperx_path):
        if not required.is_file():
            raise FileNotFoundError(required)
    if not speakerlab_root.is_dir():
        raise FileNotFoundError(speakerlab_root)

    torch.set_num_threads(max(1, args.threads))
    device = torch.device("cpu")

    print("Loading source audio...")
    waveform = read_audio(audio_path)
    audio_duration = waveform.shape[1] / SAMPLE_RATE
    print(f"Audio duration: {audio_duration:.3f} sec")

    print("Reading WhisperX aligned records and reassembling utterances...")
    segments, segmentation_stats = load_utterances(
        whisperx_path, audio_duration, args.max_part_gap
    )
    speech_segments = [s for s in segments if s["segment_type"] == "speech"]
    event_segments = [s for s in segments if s["segment_type"] != "speech"]
    anchors = [s for s in speech_segments if s["duration"] >= args.anchor_min_seconds]
    candidates = [
        s for s in speech_segments
        if args.candidate_min_seconds <= s["duration"] < args.anchor_min_seconds
    ]
    too_short = [s for s in speech_segments if s["duration"] < args.candidate_min_seconds]

    segmentation_stats.update({
        "speech_utterances": len(speech_segments),
        "event_utterances_excluded_from_speaker_model": len(event_segments),
        "anchor_utterances": len(anchors),
        "short_candidate_utterances": len(candidates),
        "speech_utterances_below_candidate_minimum": len(too_short),
        "anchor_min_seconds": args.anchor_min_seconds,
        "candidate_min_seconds": args.candidate_min_seconds,
        "max_part_gap_seconds": args.max_part_gap,
    })

    print(f"Utterances after reassembly: {len(segments)}")
    print(f"Speech utterances: {len(speech_segments)}")
    print(f"Non-speech/event utterances excluded: {len(event_segments)}")
    print(f"Long speaker anchors (>= {args.anchor_min_seconds:.2f}s): {len(anchors)}")
    print(f"Short candidates ({args.candidate_min_seconds:.2f}-{args.anchor_min_seconds:.2f}s): {len(candidates)}")
    print(f"Speech too short for this pass: {len(too_short)}")

    if len(anchors) < 10:
        raise RuntimeError(
            f"Only {len(anchors)} long speech anchors were found. At least 10 are required."
        )

    print("Loading ECAPA-TDNN and Spectral clustering...")
    feature_extractor, embedding_model, cluster = build_models(
        speakerlab_root, args.model_cache, device
    )

    print("Extracting native-duration embeddings for long speech anchors...")
    anchor_embeddings = []
    for number, item in enumerate(anchors, start=1):
        emb = extract_one_embedding(
            waveform, item, feature_extractor, embedding_model,
            device, args.context_seconds,
        )
        anchor_embeddings.append(emb)
        if number == 1 or number % 10 == 0 or number == len(anchors):
            print(f"  anchors: {number}/{len(anchors)}")
    anchor_embeddings = np.stack(anchor_embeddings).astype(np.float32)

    if anchor_embeddings.ndim != 2 or anchor_embeddings.shape[0] != len(anchors):
        raise RuntimeError(f"Unexpected anchor embedding shape: {anchor_embeddings.shape}")

    print("Clustering long speech anchors (automatic speaker count)...")
    np.random.seed(42)
    torch.manual_seed(42)
    anchor_labels = np.asarray(cluster(anchor_embeddings, speaker_num=None), dtype=np.int64)
    if anchor_labels.shape[0] != len(anchors):
        raise RuntimeError("Clustering returned an unexpected number of anchor labels.")

    raw_labels = sorted(int(x) for x in np.unique(anchor_labels) if int(x) >= 0)
    remap = {old: new for new, old in enumerate(raw_labels)}
    anchor_labels = np.asarray(
        [remap.get(int(x), -1) for x in anchor_labels], dtype=np.int64
    )

    normalized_anchors, prototypes, members = build_prototypes(
        anchor_embeddings, anchor_labels, args.min_prototype_size
    )
    min_cosine, min_margin, calibration = calibrate_assignment_thresholds(
        normalized_anchors,
        anchor_labels,
        prototypes,
        members,
        args.min_calibration_points,
        args.calibration_quantile,
        args.fallback_min_cosine,
        args.fallback_min_margin,
    )

    print(f"Anchor clusters found: {len(raw_labels)}")
    print(f"Clusters usable as short-utterance prototypes: {len(prototypes)}")
    print(f"Short assignment thresholds: cosine >= {min_cosine:.3f}, margin >= {min_margin:.3f}")

    anchor_indices = {item["segment_index"] for item in anchors}
    anchor_label_by_index = {
        item["segment_index"]: int(label)
        for item, label in zip(anchors, anchor_labels)
        if int(label) >= 0
    }

    candidate_embeddings: dict[int, np.ndarray] = {}
    candidate_embedding_failures: dict[int, str] = {}
    if candidates and prototypes:
        print("Extracting native-duration embeddings for short speech candidates...")
        for number, item in enumerate(candidates, start=1):
            try:
                emb = extract_one_embedding(
                    waveform, item, feature_extractor, embedding_model,
                    device, args.context_seconds,
                )
                candidate_embeddings[item["segment_index"]] = emb
            except Exception as exc:
                candidate_embedding_failures[item["segment_index"]] = (
                    f"{type(exc).__name__}: {exc}"
                )
                print(
                    f"  WARNING: short candidate {item['segment_index']} could not be embedded: "
                    f"{type(exc).__name__}: {exc}"
                )
            if number == 1 or number % 10 == 0 or number == len(candidates):
                print(f"  short candidates: {number}/{len(candidates)}")
    elif candidates:
        print("No multi-example anchor prototypes are available; short utterances will remain unassigned.")

    candidate_assignments: dict[int, dict[str, Any]] = {}
    for item in candidates:
        index = item["segment_index"]
        emb = candidate_embeddings.get(index)
        if emb is None or not prototypes:
            candidate_assignments[index] = {
                "speaker": None,
                "candidate_speaker": None,
                "candidate_similarity": None,
                "candidate_margin": None,
                "assignment_status": (
                    "embedding_failed" if index in candidate_embedding_failures
                    else "no_usable_prototype"
                ),
                "embedding_error": candidate_embedding_failures.get(index),
            }
            continue

        normalized = emb / max(float(np.linalg.norm(emb)), 1e-12)
        ranked = sorted(
            (
                (int(label), float(np.dot(normalized, centroid)))
                for label, centroid in prototypes.items()
            ),
            key=lambda pair: pair[1],
            reverse=True,
        )
        best_label, best_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else -1.0
        margin = best_score - second_score
        passed = best_score >= min_cosine and margin >= min_margin

        candidate_assignments[index] = {
            "speaker": best_label if passed else None,
            "candidate_speaker": best_label,
            "candidate_similarity": round(best_score, 4),
            "candidate_margin": round(margin, 4),
            "assignment_status": "assigned_by_anchor_similarity" if passed else "abstained_low_similarity_or_margin",
            "embedding_error": None,
        }

    output: dict[str, dict[str, Any]] = {}
    audit_segments = []
    for item in segments:
        index = item["segment_index"]
        speaker = None
        role = "excluded_event"
        candidate_info = {
            "candidate_speaker": None,
            "candidate_similarity": None,
            "candidate_margin": None,
            "assignment_status": "excluded_non_speech_event",
        }

        if item["segment_type"] == "speech":
            if index in anchor_label_by_index:
                speaker = anchor_label_by_index[index]
                role = "anchor"
                candidate_info = {
                    "candidate_speaker": speaker,
                    "candidate_similarity": None,
                    "candidate_margin": None,
                    "assignment_status": "clustered_anchor",
                    "embedding_error": None,
                }
            elif index in anchor_indices:
                role = "anchor_cluster_noise"
                candidate_info = {
                    "candidate_speaker": None,
                    "candidate_similarity": None,
                    "candidate_margin": None,
                    "assignment_status": "clusterer_noise",
                    "embedding_error": None,
                }
            elif index in candidate_assignments:
                candidate_info = candidate_assignments[index]
                speaker = candidate_info["speaker"]
                role = "short_candidate"
            else:
                role = "too_short_for_embedding"
                candidate_info = {
                    "candidate_speaker": None,
                    "candidate_similarity": None,
                    "candidate_margin": None,
                    "assignment_status": "too_short_for_embedding",
                }

        start = round(float(item["start"]), 3)
        end = round(float(item["end"]), 3)
        key = f"{audio_path.stem}_{start:.3f}_{end:.3f}_{index:03d}"
        output[key] = {"start": start, "stop": end, "speaker": speaker}

        audit_segments.append({
            "start": start,
            "end": end,
            "speaker": speaker,
            "candidate_speaker": candidate_info["candidate_speaker"],
            "candidate_similarity": candidate_info["candidate_similarity"],
            "candidate_margin": candidate_info["candidate_margin"],
            "assignment_status": candidate_info["assignment_status"],
            "embedding_error": candidate_info.get("embedding_error"),
            "segment_index": index,
            "source_segment_id": item["source_segment_id"],
            "source_segment_index": item["source_segment_index"],
            "aligned_part_indices": item["aligned_part_indices"],
            "duration": round(float(item["duration"]), 3),
            "segment_type": item["segment_type"],
            "embedding_role": role,
            "text": item["text"],
            "manual_review_required": item["manual_review_required"],
        })

    anchor_counts = defaultdict(int)
    anchor_seconds = defaultdict(float)
    assigned_counts = defaultdict(int)
    assigned_seconds = defaultdict(float)
    for item in audit_segments:
        if item["speaker"] is not None:
            label = int(item["speaker"])
            assigned_counts[label] += 1
            assigned_seconds[label] += item["duration"]
            if item["embedding_role"] == "anchor":
                anchor_counts[label] += 1
                anchor_seconds[label] += item["duration"]

    cluster_stats = {
        str(label): {
            "anchor_utterances": int(anchor_counts[label]),
            "anchor_speech_seconds": round(anchor_seconds[label], 3),
            "total_assigned_utterances_including_short": int(assigned_counts[label]),
            "total_assigned_speech_seconds": round(assigned_seconds[label], 3),
            "prototype_available": label in prototypes,
        }
        for label in sorted(assigned_counts)
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() != ".json":
        output_path = output_path.with_suffix(".json")
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    audit_path = output_path.with_name(output_path.stem + ".audit.json")

    metadata = {
        "experiment": "speech_only_long_anchor_ecapa_spectral_with_short_utterance_matching",
        "engine": (
            "WhisperX source-record utterance reassembly + explicit event filtering + "
            "native-duration ECAPA-TDNN embeddings + Spectral anchor clustering + "
            "cosine prototype matching for shorter speech"
        ),
        "source_audio": str(audio_path),
        "segmentation_json": str(whisperx_path),
        "segmentation_source": "automatic WhisperX aligned_records only; no speaker names or manual character transcript used",
        "embedding_model": MODEL_ID,
        "embedding_model_revision": MODEL_REVISION,
        "embedding_dimension": int(anchor_embeddings.shape[1]),
        "inference_device": "cpu",
        "padding": "none; each crop is embedded at native duration",
        "context_seconds": args.context_seconds,
        "anchor_min_seconds": args.anchor_min_seconds,
        "candidate_min_seconds": args.candidate_min_seconds,
        "min_prototype_size": args.min_prototype_size,
        "speaker_count": len(raw_labels),
        "speaker_labels": sorted(int(x) for x in np.unique(anchor_labels) if int(x) >= 0),
        "cluster_stats": cluster_stats,
        "short_assignment_calibration": calibration,
        "embedding_archive": str(output_path.with_name(output_path.stem + ".embeddings.npz")),
        "segmentation_stats": segmentation_stats,
        "segments": audit_segments,
        "important": (
            "Short-segment assignments are provisional cosine matches to long-utterance "
            "anchor prototypes. The thresholds are unsupervised and must be evaluated "
            "against the independent manual benchmark; null is intentional abstention."
        ),
    }
    audit_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    embedding_path = output_path.with_name(output_path.stem + ".embeddings.npz")
    successful_candidate_indices = sorted(candidate_embeddings)
    successful_candidate_matrix = (
        np.stack([candidate_embeddings[i] for i in successful_candidate_indices]).astype(np.float32)
        if successful_candidate_indices else np.empty((0, anchor_embeddings.shape[1]), dtype=np.float32)
    )
    np.savez_compressed(
        embedding_path,
        anchor_embeddings=anchor_embeddings,
        anchor_segment_indices=np.asarray([x["segment_index"] for x in anchors], dtype=np.int64),
        anchor_labels=anchor_labels,
        candidate_embeddings=successful_candidate_matrix,
        candidate_segment_indices=np.asarray(successful_candidate_indices, dtype=np.int64),
    )

    summary_path = output_path.with_name(output_path.stem + ".summary.json")
    summary = {
        "experiment": metadata["experiment"],
        "source_audio": str(audio_path),
        "utterance_count": len(segments),
        "speech_utterances": len(speech_segments),
        "excluded_event_utterances": len(event_segments),
        "anchor_count": len(anchors),
        "short_candidate_count": len(candidates),
        "too_short_speech_count": len(too_short),
        "speaker_count": len(raw_labels),
        "prototype_count": len(prototypes),
        "assigned_short_count": sum(
            1 for item in candidate_assignments.values() if item["speaker"] is not None
        ),
        "abstained_short_count": sum(
            1 for item in candidate_assignments.values() if item["speaker"] is None
        ),
        "short_embedding_failures": len(candidate_embedding_failures),
        "cluster_stats": cluster_stats,
        "short_assignment_calibration": calibration,
        "json": str(output_path),
        "audit": str(audit_path),
        "embeddings": str(embedding_path),
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n========== COMPLETE ==========")
    print(f"Utterances: {len(segments)}")
    print(f"Speech-only anchors: {len(anchors)}")
    print(f"Excluded event segments: {len(event_segments)}")
    print(f"Automatic anchor speakers: {len(raw_labels)}")
    print(f"Short candidates assigned: {summary['assigned_short_count']}/{len(candidates)}")
    print(f"Speech shorter than candidate minimum: {len(too_short)}")
    print(f"JSON: {output_path}")
    print(f"Audit: {audit_path}")
    print(f"Summary: {summary_path}")
    print(f"Embeddings: {embedding_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
