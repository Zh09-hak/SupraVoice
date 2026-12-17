#!/usr/bin/env python3
"""Fully automatic speaker grouping on turns cut from ASR word timestamps.

Turns are split at sentence punctuation or a pause, then embedded and clustered.
No reference data is used. Writes an RTTM for the project evaluator.

    python scripts/supravoice_word_turn_diarize.py --wav path/to/audio.wav \\
        --asr-dir path/to/parakeet_model --model path/to/speaker_model.onnx --out output/diarization

For an alignment file, replace --asr-dir with --alignment path/to/alignment.json.
For multi-channel media, pass --channel N (zero-based) or explicitly --downmix mean.
"""
import argparse, csv, json, re, sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from supravoice.audio import TARGET_SAMPLE_RATE, load_mono_audio

import numpy as np
import sherpa_onnx
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from supravoice_embedding_benchmark import embed

SR = TARGET_SAMPLE_RATE
EVENT = re.compile(r"\*[^*]*\*")


def whisperx_words(path):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    words = []
    for record in data["aligned_records"]:
        if EVENT.search(record.get("source_text", "")):  # *gunshot*, *sniff*
            continue
        words += [w for w in record["words"] if "start" in w and "end" in w]
    return words


def chunks(audio, max_s=28.0, min_s=18.0):
    """Cut long audio at the quietest 100 ms between min_s and max_s."""
    hop, pos = SR // 10, 0
    while len(audio) - pos > max_s * SR:
        a, b = pos + int(min_s * SR), pos + int(max_s * SR)
        energy = [np.mean(audio[i:i + hop] ** 2) for i in range(a, b, hop)]
        cut = a + int(np.argmin(energy)) * hop + hop // 2
        yield pos / SR, audio[pos:cut]
        pos = cut
    yield pos / SR, audio[pos:]


def parakeet_words(audio, model_dir, threads, chunk_min_seconds=18.0, chunk_max_seconds=28.0,
                   token_duration_seconds=0.16):
    """Words with approximate timestamps from a sherpa-onnx Parakeet transducer."""
    d = Path(model_dir)
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(d / "encoder.int8.onnx"), decoder=str(d / "decoder.int8.onnx"),
        joiner=str(d / "joiner.int8.onnx"), tokens=str(d / "tokens.txt"),
        model_type="nemo_transducer", num_threads=threads)
    words = []
    for offset, part in chunks(audio, max_s=chunk_max_seconds, min_s=chunk_min_seconds):
        stream = rec.create_stream()
        stream.accept_waveform(SR, part)
        rec.decode_stream(stream)
        new_word = True
        for token, ts in zip(stream.result.tokens, stream.result.timestamps):
            text = token.replace("\u2581", " ")
            start, end = offset + ts, offset + ts + token_duration_seconds  # approximate token end
            if new_word or text.startswith(" "):
                if not text.strip():
                    new_word = True
                    continue
                words.append({"word": text.strip(), "start": start, "end": end})
                new_word = False
            else:
                words[-1]["word"] += text
                if text.strip(".?!,"):  # punctuation does not extend the word
                    words[-1]["end"] = end
    return words


def turns_from_words(words, pause, punctuation):
    words.sort(key=lambda w: w["start"])
    turns, current = [], []
    for w in words:
        if current:
            gap = w["start"] - current[-1]["end"]
            sentence_end = punctuation and current[-1]["word"].rstrip('"').endswith((".", "?", "!"))
            if gap >= pause or sentence_end:
                turns.append(current)
                current = []
        current.append(w)
    if current:
        turns.append(current)
    return [(t[0]["start"], max(w["end"] for w in t)) for t in turns]


def cluster(emb, threshold):
    dist = np.clip(1 - emb @ emb.T, 0, None)
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0)
    if len(emb) == 0:
        raise ValueError("Cannot cluster an empty embedding array")
    if len(emb) == 1:
        return np.ones(1, dtype=int)
    return fcluster(linkage(squareform(dist, checks=False), method="average"), threshold, criterion="distance")


def cluster_two_stage(emb, durations, threshold, short_seconds):
    """Group turns of at least short_seconds, then give each short turn to the nearest group.

    Very short turns (a word or two) carry too little voice to be grouped on their own.
    Returns (labels, similarity to the chosen group).
    """
    if short_seconds <= 0 or not (durations >= short_seconds).any():
        labels = cluster(emb, threshold)
        centers = {k: emb[labels == k].mean(axis=0) for k in set(labels)}
        sims = np.array([emb[i] @ centers[k] / np.linalg.norm(centers[k]) for i, k in enumerate(labels)])
        return labels, sims
    long_idx = np.where(durations >= short_seconds)[0]
    labels = np.zeros(len(emb), dtype=int)
    labels[long_idx] = cluster(emb[long_idx], threshold)
    ids = sorted(set(labels[long_idx]))
    centers = np.stack([emb[long_idx][labels[long_idx] == k].mean(axis=0) for k in ids])
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    sims = np.zeros(len(emb))
    for i in range(len(emb)):
        scores = centers @ emb[i]
        if durations[i] < short_seconds:
            labels[i] = ids[int(np.argmax(scores))]
        sims[i] = scores[ids.index(labels[i])]
    return labels, sims


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--wav", required=True, help="Source audio file")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--alignment", help="WhisperX alignment JSON for this source audio")
    source.add_argument("--asr-dir", help="Parakeet model folder; transcribes the source audio")
    ap.add_argument("--out", required=True, help="Output directory for this run")
    ap.add_argument("--channel", type=int, help="zero-based channel to select from multi-channel source audio")
    ap.add_argument("--downmix", choices=["mean"], help="explicitly average all source channels")
    ap.add_argument("--pause", type=float, default=0.3)
    ap.add_argument("--no-punctuation", action="store_true")
    ap.add_argument("--min-seconds", type=float, default=0.3)
    ap.add_argument("--short-seconds", type=float, default=0.8,
                    help="turns shorter than this join the nearest group instead of forming their own (0 = off)")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.65, 0.70, 0.75])
    ap.add_argument("--chunk-min-seconds", type=float, default=18.0)
    ap.add_argument("--chunk-max-seconds", type=float, default=28.0)
    ap.add_argument("--token-duration-seconds", type=float, default=0.16,
                    help="approximate token end extension used by this Parakeet adapter")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    audio, audio_metadata = load_mono_audio(
        args.wav, channel_index=args.channel, downmix=args.downmix
    )
    if args.asr_dir:
        if not 0 < args.chunk_min_seconds < args.chunk_max_seconds:
            ap.error("--chunk-min-seconds must be positive and smaller than --chunk-max-seconds")
        if args.token_duration_seconds <= 0:
            ap.error("--token-duration-seconds must be positive")
        words = parakeet_words(
            audio, args.asr_dir, args.threads, args.chunk_min_seconds,
            args.chunk_max_seconds, args.token_duration_seconds
        )
    else:
        words = whisperx_words(args.alignment)
    turns = [t for t in turns_from_words(words, args.pause, not args.no_punctuation)
             if t[1] - t[0] >= args.min_seconds]
    if not turns:
        ap.error("No usable speech turns were produced. Check the audio channel, ASR/alignment input, and segmentation settings.")
    ex = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=args.model, num_threads=args.threads))
    emb = np.stack([embed(ex, audio, s, e) for s, e in turns])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name, model = Path(args.wav).stem, Path(args.model).stem
    (out / f"{name}_words.json").write_text(json.dumps(words, ensure_ascii=False, indent=1), encoding="utf-8")
    run_manifest = {
        "source_audio": audio_metadata,
        "asr": {"backend": "Parakeet/sherpa-onnx" if args.asr_dir else "WhisperX alignment JSON",
                "model_or_alignment": args.asr_dir or args.alignment},
        "speaker_embedding_model": model,
        "segmentation": {"pause_seconds": args.pause, "punctuation_enabled": not args.no_punctuation,
                         "minimum_turn_seconds": args.min_seconds},
        "clustering": {"thresholds": args.thresholds, "short_turn_seconds": args.short_seconds},
        "parakeet_chunking": {"minimum_chunk_seconds": args.chunk_min_seconds,
                              "maximum_chunk_seconds": args.chunk_max_seconds,
                              "approximate_token_duration_seconds": args.token_duration_seconds}
                           if args.asr_dir else None,
        "threads": args.threads,
    }
    (out / f"{name}_{model}_run_manifest.json").write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for threshold in args.thresholds:
        durations = np.array([e - s for s, e in turns])
        labels, sims = cluster_two_stage(emb, durations, threshold, args.short_seconds)
        path = out / f"{name}_{model}_t{int(round(threshold * 100)):03d}.rttm"
        path.write_text("".join(
            f"SPEAKER {name} 1 {s:.3f} {e - s:.3f} <NA> <NA> speaker_{k} <NA> <NA>\n"
            for (s, e), k in zip(turns, labels)), encoding="utf-8")
        with path.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["start", "end", "group", "low_confidence", "similarity_to_group"])
            for (a, b), k, sim in zip(turns, labels, sims):
                w.writerow([f"{a:.3f}", f"{b:.3f}", f"speaker_{k}", int(b - a < args.short_seconds), f"{sim:.3f}"])
        print(f"turns={len(turns)} threshold={threshold} speakers={len(set(labels))} -> {path}")


if __name__ == "__main__":
    main()
