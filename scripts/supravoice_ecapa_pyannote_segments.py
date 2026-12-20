from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio


MODEL_ID = "iic/speech_ecapa-tdnn_sv_en_voxceleb_16k"
MODEL_REVISION = "v1.0.1"
CHECKPOINT_NAME = "ecapa_tdnn.bin"
SAMPLE_RATE = 16000
MIN_SEGMENT_SECONDS = 0.65
MIN_MODEL_SECONDS = 1.5
MAX_SEGMENT_SECONDS = 5.0
LONG_SEGMENT_STEP_SECONDS = 4.0
BATCH_SIZE = 16


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", required=True)
    parser.add_argument("--pyannote-json", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--speakerlab-root", default=r"C:\SupraVoice_Benchmark\tools\3D-Speaker")
    parser.add_argument("--model-cache", default=None)
    parser.add_argument("--threads", type=int, default=4)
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


def load_turns(path: Path, audio_duration: float):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    turns = data.get("exclusive_speaker_diarization")
    if not isinstance(turns, list) or not turns:
        raise RuntimeError(
            "The pyannote JSON must contain a non-empty 'exclusive_speaker_diarization' list. "
            "Use the Community-1 result with exclusive turns."
        )

    valid = []
    dropped = 0
    for index, turn in enumerate(turns):
        try:
            start = max(0.0, float(turn["start"]))
            end = min(audio_duration, float(turn.get("end", turn.get("stop"))))
        except (TypeError, ValueError, KeyError):
            dropped += 1
            continue
        duration = end - start
        if duration < MIN_SEGMENT_SECONDS:
            dropped += 1
            continue
        valid.append({
            "source_turn_index": index,
            "start": start,
            "end": end,
            "duration": duration,
            "pyannote_speaker": str(turn.get("speaker", "UNKNOWN")),
        })

    valid.sort(key=lambda item: (item["start"], item["end"]))
    if len(valid) < 40:
        raise RuntimeError(
            f"Only {len(valid)} usable pyannote turns remain. At least 40 are needed "
            "for this full-scene clustering experiment."
        )
    return valid, dropped


def make_embedding_segments(turns):
    segments = []
    for turn in turns:
        start = turn["start"]
        end = turn["end"]
        duration = end - start
        if duration <= MAX_SEGMENT_SECONDS:
            segments.append({**turn, "start": start, "end": end})
            continue

        cursor = start
        while cursor + MAX_SEGMENT_SECONDS < end:
            piece_end = cursor + MAX_SEGMENT_SECONDS
            segments.append({
                **turn,
                "start": cursor,
                "end": piece_end,
                "parent_start": start,
                "parent_end": end,
            })
            cursor += LONG_SEGMENT_STEP_SECONDS

        if end - cursor >= MIN_SEGMENT_SECONDS:
            segments.append({
                **turn,
                "start": cursor,
                "end": end,
                "parent_start": start,
                "parent_end": end,
            })

    return segments


def build_ecapa_and_cluster(speakerlab_root: Path, model_cache: str | None, device: torch.device):
    sys.path.insert(0, str(speakerlab_root))

    from speakerlab.utils.config import Config
    from speakerlab.utils.builder import build
    from speakerlab.utils.utils import download_model_from_modelscope, circle_pad

    model_dir = Path(download_model_from_modelscope(MODEL_ID, MODEL_REVISION, model_cache))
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


def extract_embeddings(segments, waveform, feature_extractor, embedding_model, circle_pad, device):
    samples = []
    for item in segments:
        left = max(0, int(round(item["start"] * SAMPLE_RATE)))
        right = min(waveform.shape[1], int(round(item["end"] * SAMPLE_RATE)))
        sample = waveform[0, left:right]
        if sample.numel() == 0:
            continue
        target_len = max(sample.numel(), int(MIN_MODEL_SECONDS * SAMPLE_RATE))
        samples.append((item, sample, target_len))

    if len(samples) != len(segments):
        raise RuntimeError("At least one candidate segment produced an empty audio crop.")

    order = sorted(range(len(samples)), key=lambda i: samples[i][2])
    embeddings = [None] * len(samples)

    with torch.inference_mode():
        for batch_start in range(0, len(order), BATCH_SIZE):
            batch_indices = order[batch_start:batch_start + BATCH_SIZE]
            batch_samples = [samples[i][1] for i in batch_indices]
            max_len = max(samples[i][2] for i in batch_indices)
            padded = [circle_pad(sample, max_len) for sample in batch_samples]
            batch_wavs = torch.stack(padded).unsqueeze(1).to(device)
            batch_features = torch.vmap(feature_extractor)(batch_wavs)
            batch_embeddings = embedding_model(batch_features).detach().cpu().numpy()
            for local_index, original_index in enumerate(batch_indices):
                embeddings[original_index] = batch_embeddings[local_index]

    return np.asarray(embeddings, dtype=np.float32)


def main():
    args = parse_args()
    audio_path = Path(args.wav).resolve()
    pyannote_path = Path(args.pyannote_json).resolve()
    output_path = Path(args.output).resolve()
    speakerlab_root = Path(args.speakerlab_root).resolve()

    for required in (audio_path, pyannote_path):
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

    print("Reading pyannote exclusive speaker turns...")
    turns, dropped = load_turns(pyannote_path, audio_duration)
    segments = make_embedding_segments(turns)
    print(f"Pyannote turns accepted: {len(turns)}")
    print(f"Short/invalid turns skipped: {dropped}")
    print(f"ECAPA embedding segments: {len(segments)}")

    print("Loading ECAPA-TDNN VoxCeleb and Spectral clustering...")
    feature_extractor, embedding_model, cluster, circle_pad = build_ecapa_and_cluster(
        speakerlab_root, args.model_cache, device
    )

    print("Extracting ECAPA embeddings from pyannote turn boundaries...")
    embeddings = extract_embeddings(
        segments, waveform, feature_extractor, embedding_model, circle_pad, device
    )
    if embeddings.ndim != 2 or embeddings.shape[0] != len(segments):
        raise RuntimeError(f"Unexpected embedding shape: {embeddings.shape}")

    print("Clustering embeddings...")
    labels = np.asarray(cluster(embeddings, speaker_num=None), dtype=np.int64)
    if labels.shape[0] != len(segments):
        raise RuntimeError("Clustering returned a different number of labels than input segments.")

    unique_labels = sorted(int(x) for x in np.unique(labels))
    remap = {old: new for new, old in enumerate(unique_labels)}

    output = {}
    audit_segments = []
    ordered = sorted(zip(segments, labels), key=lambda pair: (pair[0]["start"], pair[0]["end"]))
    for index, (segment, raw_label) in enumerate(ordered):
        speaker = remap[int(raw_label)]
        start = round(float(segment["start"]), 3)
        end = round(float(segment["end"]), 3)
        key = f"{audio_path.stem}_{start:.3f}_{end:.3f}_{index:03d}"
        output[key] = {"start": start, "stop": end, "speaker": speaker}
        audit_segments.append({
            "start": start,
            "end": end,
            "speaker": speaker,
            "source_turn_index": segment["source_turn_index"],
            "pyannote_speaker_ignored": segment["pyannote_speaker"],
            "duration": round(end - start, 3),
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    audit_path = output_path.with_name(output_path.stem + ".audit.json")
    metadata = {
        "engine": "pyannote Community-1 exclusive turns + ECAPA-TDNN VoxCeleb embeddings + Spectral clustering",
        "source_audio": str(audio_path),
        "segmentation_json": str(pyannote_path),
        "embedding_model": MODEL_ID,
        "embedding_model_revision": MODEL_REVISION,
        "embedding_dimension": int(embeddings.shape[1]),
        "segment_count": len(segments),
        "speaker_count": len(unique_labels),
        "speaker_labels": list(range(len(unique_labels))),
        "short_or_invalid_pyannote_turns_skipped": dropped,
        "segments": audit_segments,
    }
    audit_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n========== COMPLETE ==========")
    print(f"Segments: {len(segments)}")
    print(f"Speakers: {len(unique_labels)}")
    print(f"JSON: {output_path}")
    print(f"Audit: {audit_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
