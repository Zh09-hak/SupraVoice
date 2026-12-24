#!/usr/bin/env python3
"""Set every wav in a folder to the same speech loudness (for models that output much too loud audio).

    python scripts\\supravoice_normalize_loudness.py results\\tts_eval\\cosyvoice3_cross
Writes to <folder>_norm. Loudness can be lowered this way; distortion that is already clipped in the file stays.
"""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--rms", type=float, default=0.056, help="target RMS (0.056 matches the reference clips)")
    args = ap.parse_args()
    src = Path(args.folder)
    out = src.with_name(src.name + "_norm")
    out.mkdir(exist_ok=True)
    for wav in sorted(src.glob("*.wav")):
        x, sr = sf.read(wav, dtype="float32")
        gain = min(args.rms / max(float(np.sqrt(np.mean(x ** 2))), 1e-6), 0.9 / max(float(np.abs(x).max()), 1e-6))
        sf.write(out / wav.name, x * gain, sr)
    print(f"{len(list(out.glob('*.wav')))} files -> {out}")


if __name__ == "__main__":
    main()
