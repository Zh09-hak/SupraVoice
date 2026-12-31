import csv
import sys
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000
base = Path("results/scene3_dub")
lines = {r["line_id"]: r for r in csv.DictReader(open(base / "lines_stress_best.csv", encoding="utf-8-sig"))}
a = Path("models/sherpa-onnx-nemo-transducer-giga-am-v3-russian-2025-12-16")
rec = sherpa_onnx.OfflineRecognizer.from_transducer(
    encoder=str(a / "encoder.int8.onnx"), decoder=str(a / "decoder.onnx"), joiner=str(a / "joiner.onnx"),
    tokens=str(a / "tokens.txt"), model_type="nemo_transducer", num_threads=6)


def norm(s):
    import re
    s = s.replace("\u0301", "").replace("+", "").lower().replace("ё", "е")
    return re.sub(r"[^а-яa-z0-9 ]+", " ", s).split()


def ed(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[len(b)]


for wav in sorted((base / "scene3_f5").glob("scene3_L*.wav")):
    ln = lines[wav.stem]
    x, sr = sf.read(wav, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        x = resample_poly(x, SR, sr).astype("float32")
    s = rec.create_stream()
    s.accept_waveform(SR, np.concatenate([x, np.zeros(SR, dtype="float32")]))
    rec.decode_stream(s)
    hyp, ref = norm(s.result.text), norm(ln["text_ru"])
    cer = ed(list("".join(hyp)), list("".join(ref))) / max(len("".join(ref)), 1)
    print(f"{wav.stem} dur={len(x)/SR:.2f}s orig={ln['orig_seconds']}s CER={cer:.0%} heard: {s.result.text}")
