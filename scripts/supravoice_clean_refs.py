#!/usr/bin/env python3
"""Denoise only the noisy reference voice clips, keeping full bandwidth, into results/tts_eval/refs_clean/.

The first version used a 16 kHz denoiser (GTCRN). It removed everything above 8 kHz and the cloned voices came out
dull and robotic. This version uses DPDFNet at 48 kHz and leaves clips that are already clean untouched.

    python scripts\\supravoice_clean_refs.py --model models\\sherpa\\dpdfnet2_48khz_hr.onnx
Download the model first (10 MB):
    curl.exe -L -o models\\sherpa\\dpdfnet2_48khz_hr.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/dpdfnet2_48khz_hr.onnx
"""
import argparse, shutil
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf


def floor_db(x, sr):
    n = int(sr * 0.05)
    fr = np.array([np.sqrt((x[i:i + n] ** 2).mean()) for i in range(0, len(x) - n, n)])
    return 20 * np.log10(max(np.percentile(fr, 10), 1e-6) / np.percentile(fr, 90))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--eval-dir", default="results/tts_eval")
    ap.add_argument("--noisy-above", type=float, default=-18.0,
                    help="denoise a clip only if its noise floor is above this many dB relative to speech")
    args = ap.parse_args()
    base = Path(args.eval_dir)
    den = sherpa_onnx.OfflineSpeechDenoiser(sherpa_onnx.OfflineSpeechDenoiserConfig(
        model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
            dpdfnet=sherpa_onnx.OfflineSpeechDenoiserDpdfNetModelConfig(model=args.model), num_threads=1)))
    out = base / "refs_clean"
    out.mkdir(exist_ok=True)
    for wav in sorted((base / "refs").glob("*.wav")):
        x, sr = sf.read(wav, dtype="float32")
        x = x.mean(axis=1) if x.ndim > 1 else x
        noise = floor_db(x, sr)
        if noise <= args.noisy_above:
            shutil.copy(wav, out / wav.name)
            print(f"{wav.name:20} noise floor {noise:4.0f} dB: clean enough, kept as is")
            continue
        r = den.run(x, sr)
        y = np.asarray(r.samples, dtype="float32")
        y *= np.abs(x).max() / max(np.abs(y).max(), 1e-6)          # keep the original peak level
        sf.write(out / wav.name, y, r.sample_rate)
        print(f"{wav.name:20} noise floor {noise:4.0f} dB -> {floor_db(y, r.sample_rate):4.0f} dB (denoised)")
    print("wrote", out)


if __name__ == "__main__":
    main()
