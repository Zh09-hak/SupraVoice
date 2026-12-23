#!/usr/bin/env python3
"""Denoise the reference voice clips (GTCRN speech enhancement, ONNX, CPU) into results/tts_eval/refs_clean/.

A noisy reference makes voice cloning copy the noise or match the voice worse. Compare the clones made from refs/ and
refs_clean/ with supravoice_tts_generate_audiocpp.py --refs-dir refs_clean.

    python scripts\\supravoice_clean_refs.py --model models\\sherpa\\gtcrn_simple.onnx
Download the model first (0.5 MB):
    curl.exe -L -o models\\sherpa\\gtcrn_simple.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx
"""
import argparse, shutil
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf
from scipy.signal import resample_poly


def floor_db(x, sr):
    n = int(sr * 0.05)
    fr = np.array([np.sqrt((x[i:i + n] ** 2).mean()) for i in range(0, len(x) - n, n)])
    return 20 * np.log10(max(np.percentile(fr, 10), 1e-6) / np.percentile(fr, 90))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--eval-dir", default="results/tts_eval")
    args = ap.parse_args()
    base = Path(args.eval_dir)
    cfg = sherpa_onnx.OfflineSpeechDenoiserConfig(model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
        gtcrn=sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(model=args.model), num_threads=2))
    den = sherpa_onnx.OfflineSpeechDenoiser(cfg)
    out = base / "refs_clean"
    out.mkdir(exist_ok=True)
    for wav in sorted((base / "refs").glob("*.wav")):
        x, sr = sf.read(wav, dtype="float32")
        x = x.mean(axis=1) if x.ndim > 1 else x
        y16 = resample_poly(x, den.sample_rate, sr).astype("float32") if sr != den.sample_rate else x
        r = den.run(y16, den.sample_rate)
        y = np.asarray(r.samples, dtype="float32")
        y *= np.abs(y16).max() / max(np.abs(y).max(), 1e-6)          # keep the original peak level
        sf.write(out / wav.name, y, r.sample_rate)
        print(f"{wav.name:20} noise floor {floor_db(y16, den.sample_rate):5.0f} dB -> {floor_db(y, r.sample_rate):5.0f} dB")
    print("wrote", out)


if __name__ == "__main__":
    main()
