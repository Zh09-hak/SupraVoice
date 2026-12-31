#!/usr/bin/env python3
"""Fully automatic diarization: pyannote segmentation 3.0 + speaker embedding (ONNX).

Writes one RTTM per clustering threshold, readable by
supravoice_evaluate_diarization.py. No character names or counts are used.

    python scripts/supravoice_sherpa_diarize.py --wav samples/fmv_0200_channel03_full.wav \
        --segmentation models/sherpa-seg/model.onnx \
        --embedding models/sherpa/wespeaker_en_voxceleb_resnet34_LM.onnx --out results/sherpa_diarization
"""
import argparse, time
from pathlib import Path

import sherpa_onnx
import soundfile as sf
from scipy.signal import resample_poly


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--segmentation", required=True)
    ap.add_argument("--embedding", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.5, 0.6, 0.7, 0.8])
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    audio, sr = sf.read(args.wav, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        audio = resample_poly(audio, 16000, sr).astype("float32")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = Path(args.wav).stem

    for threshold in args.thresholds:
        config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=args.segmentation),
                num_threads=args.threads),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=args.embedding, num_threads=args.threads),
            clustering=sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=threshold),
            min_duration_on=0.2, min_duration_off=0.3)
        started = time.time()
        turns = sherpa_onnx.OfflineSpeakerDiarization(config).process(audio).sort_by_start_time()
        path = out / f"{name}_t{int(round(threshold * 100)):03d}.rttm"
        path.write_text("".join(
            f"SPEAKER {name} 1 {t.start:.3f} {t.end - t.start:.3f} <NA> <NA> speaker_{t.speaker} <NA> <NA>\n"
            for t in turns), encoding="utf-8")
        print(f"threshold={threshold} turns={len(turns)} speakers={len({t.speaker for t in turns})} "
              f"seconds={time.time() - started:.1f} -> {path}", flush=True)


if __name__ == "__main__":
    main()
