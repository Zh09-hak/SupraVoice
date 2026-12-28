#!/usr/bin/env python3
"""Generate the TTS test lines with a Russian fine-tune of F5-TTS (Misha24-10/F5-TTS_RUSSIAN, CC BY-NC 4.0).

Why this model: it is trained on Russian, takes word stress as a plus before the stressed vowel and clones a voice
from a short reference. Versions (folders in the Hugging Face repository):
    F5TTS_v1_Base_accent_tune   every training sentence had stress marks
    F5TTS_v1_Base_v4_winter     the version the revoice game-dubbing project chose

Setup (a separate environment; on Windows pip installs a CPU build of PyTorch):
    conda create -n f5 python=3.11 -y
    conda activate f5
    pip install f5-tts huggingface_hub soundfile
Run from the repository root:
    python scripts\\supravoice_tts_f5.py --variant F5TTS_v1_Base_accent_tune --name f5_accent
Several takes per line, best one kept by listening back with the Russian recognizer (needs pip install sherpa-onnx scipy):
    ... --takes 3 --asr-dir models\\sherpa-onnx-nemo-transducer-giga-am-v3-russian-2025-12-16
"""
import argparse, csv, re, shutil, time
from pathlib import Path
import soundfile as sf
import torch
import torchaudio
import os
from pathlib import Path

conda_bin = Path(os.sys.prefix) / "Library" / "bin"
if conda_bin.is_dir():
    os.add_dll_directory(str(conda_bin))

REPO = "Misha24-10/F5-TTS_RUSSIAN"
ACUTE = "\u0301"


def to_plus(text):
    """дела́ -> дел+а (the stress notation this model was trained with)."""
    out, i = [], 0
    while i < len(text):
        if i + 1 < len(text) and text[i + 1] == ACUTE:
            out.append("+" + text[i])
            i += 2
        else:
            if text[i] != ACUTE:
                out.append(text[i])
            i += 1
    return "".join(out)


def speech_seconds(text, original, cps):
    """How long the Russian line should be. F5 guesses it from the UTF-8 byte count of the reference and new text, which
    doubles the length when the reference is English (1 byte per letter) and the line is Russian (2 bytes)."""
    letters = len(text.replace("+", "").replace(ACUTE, ""))
    seconds = letters / cps + 0.25
    if original > seconds:                       # a slow original line: follow it, but not too far
        seconds = min(original, seconds * 1.2)
    return max(seconds, 0.7)


def prepare_reference(src, folder, tail=0.7):
    """Fade the clip out and add silence. Without it a reference that ends mid-word leaks into the new line."""
    import numpy as np
    import soundfile as sf
    x, sr = sf.read(src, dtype="float32")
    x = x.mean(axis=1) if x.ndim > 1 else x
    n = int(0.03 * sr)
    x[-n:] *= np.linspace(1, 0, n, dtype="float32")
    folder.mkdir(exist_ok=True)
    path = folder / Path(src).name
    y = np.concatenate([x, np.zeros(int(tail * sr), dtype="float32")])
    sf.write(path, y, sr)
    return str(path), len(y) / sr


def trim_silence(wave, sr):
    """Cut leading and trailing quiet parts, keeping a short margin."""
    import numpy as np
    n = int(0.02 * sr)
    level = np.array([np.sqrt(np.mean(wave[i:i + n] ** 2)) for i in range(0, max(len(wave) - n, 1), n)])
    loud = np.where(level > max(0.04 * level.max(), 1e-4))[0]
    if len(loud) == 0:
        return wave
    return wave[max(loud[0] * n - int(0.05 * sr), 0): (loud[-1] + 1) * n + int(0.12 * sr)]


def model_files(variant):
    from huggingface_hub import hf_hub_download, list_repo_files
    files = list_repo_files(REPO)
    inside = [f for f in files if f.startswith(variant + "/")]
    weights = [f for f in inside if f.endswith(".safetensors")] or [f for f in inside if f.endswith(".pt")]
    if not weights:
        folders = sorted({f.split("/")[0] for f in files if "/" in f})
        raise SystemExit(f"no model file in '{variant}'. Folders in the repository: {folders}")
    # prefer the small inference file, then the highest training step (numeric, so 100 comes after 90)
    weights.sort(key=lambda f: ("inference" in f, [int(n) for n in re.findall(r"\d+", f.split("/")[-1])]))
    vocab = next((v for v in (f"{variant}/vocab.txt", "F5TTS_v1_Base/vocab.txt", "vocab.txt") if v in files), None)
    if vocab is None:
        raise SystemExit("vocab.txt not found in the repository")
    print("model file:", weights[-1], "| vocabulary:", vocab)
    return hf_hub_download(REPO, weights[-1]), hf_hub_download(REPO, vocab)


def make_scorer(asr_dir):
    """Character error rate of a wav against its text, using the Russian recognizer."""
    import numpy as np
    import sherpa_onnx
    from supravoice_tts_benchmark import SR, edit_distance, load, norm_text
    a = Path(asr_dir)
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(a / "encoder.int8.onnx"), decoder=str(a / "decoder.onnx"), joiner=str(a / "joiner.onnx"),
        tokens=str(a / "tokens.txt"), model_type="nemo_transducer", num_threads=4)

    def cer(path, text):
        s = rec.create_stream()
        s.accept_waveform(SR, np.concatenate([load(path), np.zeros(SR, dtype="float32")]))
        rec.decode_stream(s)
        ref, hyp = "".join(norm_text(text)), "".join(norm_text(s.result.text))
        return edit_distance(list(hyp), list(ref)) / max(len(ref), 1)

    return cer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="F5TTS_v1_Base_accent_tune")
    ap.add_argument("--name", required=True, help="output folder under results/tts_eval")
    ap.add_argument("--eval-dir", default="results/tts_eval")
    ap.add_argument("--lines", help="default: <eval-dir>/lines_stress_best.csv")
    ap.add_argument("--refs-dir", default="refs_clean")
    ap.add_argument("--takes", type=int, default=1)
    ap.add_argument("--asr-dir", help="needed to choose among several takes")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--cps", type=float, default=14.0, help="Russian letters per second used to set the line length")
    ap.add_argument("--nfe", type=int, default=32, help="generation steps; 16 is about twice as fast")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", help="cpu or cuda (ROCm builds also call themselves cuda); default: automatic")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    if args.takes > 1 and not args.asr_dir:
        ap.error("--takes needs --asr-dir")

    base = Path(args.eval_dir)
    lines = list(csv.DictReader(open(args.lines or base / "lines_stress_best.csv", encoding="utf-8-sig")))[: args.limit]
    refs = {r["character"]: r for r in csv.DictReader(open(base / "refs.csv", encoding="utf-8-sig"))}
    out_dir = base / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    scorer = make_scorer(args.asr_dir) if args.takes > 1 else None

    ckpt, vocab = model_files(args.variant)
    from f5_tts.api import F5TTS
    from f5_tts.infer.utils_infer import infer_process
    from f5_tts.model.utils import seed_everything
    
    def _soundfile_load(filepath, *args, **kwargs):
        data, sr = sf.read(filepath, dtype="float32", always_2d=True)
        return torch.from_numpy(data.T).contiguous(), sr

    torchaudio.load = _soundfile_load
    tts = F5TTS(model="F5TTS_v1_Base", ckpt_file=ckpt, vocab_file=vocab, device=args.device)

    for i, ln in enumerate(lines, 1):
        out = out_dir / f"{ln['line_id']}.wav"
        if out.exists():
            continue
        ref = refs[ln["character"]]
        ref_wav, ref_seconds = prepare_reference(base / args.refs_dir / Path(ref["ref_wav"]).name, out_dir / "_refs")
        ref_text = ref["ref_text_en"].rstrip(". ") + ". "
        text = to_plus(ln["text_ru"])
        length = speech_seconds(text, float(ln["orig_seconds"]), args.cps) / args.speed
        started, takes = time.time(), []
        for k in range(args.takes):
            wav = out if args.takes == 1 else out_dir / "takes" / f"{ln['line_id']}_{k}.wav"
            wav.parent.mkdir(exist_ok=True)
            seed_everything(args.seed + k)
            # infer_process directly: F5's own preprocessing would cut the added silence, and fix_duration replaces
            # its byte-count length guess
            wave, sr, _ = infer_process(ref_wav, ref_text, text, tts.ema_model, tts.vocoder,
                                        mel_spec_type=tts.mel_spec_type, nfe_step=args.nfe,
                                        fix_duration=ref_seconds + length, device=tts.device, show_info=lambda *a, **kw: None)
            sf.write(wav, trim_silence(wave, sr), sr)
            takes.append((scorer(wav, ln["text_ru"]) if scorer else 0.0, k, wav))
        best = min(takes)
        if args.takes > 1:
            shutil.copy(best[2], out)
        print(f"[{i}/{len(lines)}] {ln['line_id']} {ln['character']:14} {time.time() - started:5.0f} s"
              + (f"  take {best[1] + 1}/{args.takes}, CER {best[0]:.0%}" if scorer else ""), flush=True)
    print(f"\n{args.name}: {len(list(out_dir.glob('*.wav')))}/{len(lines)} files in {out_dir}")


if __name__ == "__main__":
    main()
