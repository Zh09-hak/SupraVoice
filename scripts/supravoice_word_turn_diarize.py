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

from supravoice.audio import TARGET_SAMPLE_RATE
from supravoice.media import load_source_mono_audio, map_interval_to_source_timeline
from supravoice.clustering import cluster_embeddings, cluster_two_stage
from supravoice.embeddings import extract_embedding
from supravoice.segmentation import turns_from_words
from supravoice.project import ProjectConfigError, load_project_profile
from supravoice.adapters import AdapterError, create_embedding_adapter, create_word_transcript

import numpy as np

# Backward-compatible alias for existing experimental scripts that import embed.
embed = extract_embedding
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
    import sherpa_onnx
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


def cluster(emb, threshold):
    """Backward-compatible alias for the reusable clustering implementation."""
    return cluster_embeddings(emb, threshold)



def _apply_project_profile(args, parser):
    """Resolve source, model and algorithm settings from an optional project profile."""
    args.project_id = None
    if args.config:
        try:
            profile = load_project_profile(args.config)
        except ProjectConfigError as exc:
            parser.error(str(exc))
        data = profile.data
        args.project_id = profile.project_id
        if args.wav is None:
            args.wav = str(profile.source_media_path)
        if args.model is None:
            args.model = str(profile.embedding_model_path)
        if args.out is None:
            args.out = str(profile.output_dir / "diarization")

        audio_options = profile.audio_loader_kwargs
        if args.channel is None and args.downmix is None:
            args.channel = audio_options.get("channel_index")
            args.downmix = audio_options.get("downmix")
        if args.audio_stream_index is None:
            args.audio_stream_index = audio_options.get("audio_stream_index")
        if args.time_offset_seconds is None:
            args.time_offset_seconds = audio_options.get("time_offset_seconds", 0.0)
        args.sample_rate_hz = data["audio"].get("sample_rate_hz", 16000)

        asr = data["asr"]
        args.asr_backend = asr["backend"]
        args.asr_model_id = asr.get("model_id")
        args.asr_revision = asr.get("revision")
        args.source_language = data["languages"]["source"]
        embedding_config = data["speaker_embedding"]
        args.embedding_backend = embedding_config["backend"]
        args.embedding_model_id = embedding_config["model_id"]
        args.embedding_revision = embedding_config.get("revision")
        selected_asr_backend = (
            "precomputed_words" if args.words else
            "whisperx_alignment" if args.alignment else
            "sherpa_parakeet" if args.asr_dir else
            asr["backend"]
        )
        if selected_asr_backend == "sherpa_parakeet" and args.sample_rate_hz != SR:
            parser.error("The current Parakeet adapter requires 16000 Hz input audio.")
        if not any((args.asr_dir, args.alignment, args.words)):
            backend = asr["backend"]
            if backend == "sherpa_parakeet":
                model_path = asr.get("model_path")
                if not model_path:
                    parser.error("project asr.model_path is required for sherpa_parakeet")
                args.asr_dir = str(profile.resolve_path(model_path))
            elif backend == "whisperx_alignment":
                alignment_path = asr.get("alignment_path")
                if not alignment_path:
                    parser.error("project asr.alignment_path is required for whisperx_alignment")
                args.alignment = str(profile.resolve_path(alignment_path))
            elif backend == "precomputed_words":
                words_path = asr.get("words_path")
                if not words_path:
                    parser.error("project asr.words_path is required for precomputed_words")
                args.words = str(profile.resolve_path(words_path))
            else:
                parser.error(
                    f"ASR backend {backend!r} is not supported by this CLI. "
                    "Supported backends: sherpa_parakeet, whisperx_alignment, precomputed_words."
                )

        segmentation = data["diarization"]["segmentation"]
        clustering = data["diarization"]["clustering"]
        args.pause = args.pause if args.pause is not None else segmentation.get("pause_seconds", 0.3)
        args.min_seconds = args.min_seconds if args.min_seconds is not None else segmentation.get("min_turn_seconds", 0.3)
        args.split_on_punctuation = (
            args.split_on_punctuation if args.split_on_punctuation is not None
            else segmentation.get("split_on_punctuation", True)
        )
        args.short_seconds = (
            args.short_seconds if args.short_seconds is not None
            else clustering.get("short_turn_seconds", 0.8)
        )
        if args.thresholds is None:
            args.thresholds = [clustering.get("distance_threshold", 0.75)]
        chunking = asr.get("chunking", {})
        args.chunk_min_seconds = args.chunk_min_seconds if args.chunk_min_seconds is not None else chunking.get("min_seconds", 18.0)
        args.chunk_max_seconds = args.chunk_max_seconds if args.chunk_max_seconds is not None else chunking.get("max_seconds", 28.0)
        args.token_duration_seconds = args.token_duration_seconds if args.token_duration_seconds is not None else chunking.get("token_duration_seconds", 0.16)
    else:
        args.sample_rate_hz = 16000
        args.asr_backend = "sherpa_parakeet"
        args.asr_model_id = None
        args.asr_revision = None
        args.source_language = None
        args.embedding_backend = "sherpa_onnx"
        args.embedding_model_id = None
        args.embedding_revision = None
        args.audio_stream_index = args.audio_stream_index
        args.time_offset_seconds = args.time_offset_seconds if args.time_offset_seconds is not None else 0.0
        args.pause = args.pause if args.pause is not None else 0.3
        args.min_seconds = args.min_seconds if args.min_seconds is not None else 0.3
        args.split_on_punctuation = args.split_on_punctuation if args.split_on_punctuation is not None else True
        args.short_seconds = args.short_seconds if args.short_seconds is not None else 0.8
        args.thresholds = args.thresholds if args.thresholds is not None else [0.65, 0.70, 0.75]
        args.chunk_min_seconds = args.chunk_min_seconds if args.chunk_min_seconds is not None else 18.0
        args.chunk_max_seconds = args.chunk_max_seconds if args.chunk_max_seconds is not None else 28.0
        args.token_duration_seconds = args.token_duration_seconds if args.token_duration_seconds is not None else 0.16

    missing = [name for name in ("wav", "model", "out") if getattr(args, name) is None]
    if missing:
        parser.error("Without --config, these arguments are required: " + ", ".join("--" + x for x in missing))
    if not any((args.asr_dir, args.alignment, args.words)):
        parser.error("Specify --asr-dir, --alignment, or --words (or configure an ASR backend).")
    if args.asr_dir and args.sample_rate_hz != SR:
        parser.error("The current Parakeet adapter requires 16000 Hz input audio.")
    if args.asr_dir and not 0 < args.chunk_min_seconds < args.chunk_max_seconds:
        parser.error("--chunk-min-seconds must be positive and smaller than --chunk-max-seconds")
    if args.asr_dir and args.token_duration_seconds <= 0:
        parser.error("--token-duration-seconds must be positive")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="optional universal project.json profile")
    ap.add_argument("--model", help="speaker embedding model path")
    ap.add_argument("--wav", help="source audio file")
    source = ap.add_mutually_exclusive_group(required=False)
    source.add_argument("--alignment", help="WhisperX alignment JSON for this source audio")
    source.add_argument("--asr-dir", help="Parakeet model folder; transcribes the source audio")
    source.add_argument("--words", help="precomputed word timestamps JSON")
    ap.add_argument("--out", help="output directory for this run")
    channel_policy = ap.add_mutually_exclusive_group(required=False)
    channel_policy.add_argument("--channel", type=int, help="zero-based channel to select from multi-channel source audio")
    channel_policy.add_argument("--downmix", choices=["mean"], help="explicitly average all source channels")
    ap.add_argument("--audio-stream-index", type=int, help="absolute ffprobe stream index for media with multiple audio tracks")
    ap.add_argument("--time-offset-seconds", type=float, default=None,
                    help="additional offset from the extracted audio timeline to the original media timeline")
    ap.add_argument("--pause", type=float, default=None)
    punctuation = ap.add_mutually_exclusive_group(required=False)
    punctuation.add_argument("--split-on-punctuation", dest="split_on_punctuation", action="store_true")
    punctuation.add_argument("--no-punctuation", dest="split_on_punctuation", action="store_false")
    ap.set_defaults(split_on_punctuation=None)
    ap.add_argument("--min-seconds", type=float, default=None)
    ap.add_argument("--short-seconds", type=float, default=None,
                    help="turns shorter than this join the nearest group instead of forming their own (0 = off)")
    ap.add_argument("--thresholds", type=float, nargs="+", default=None)
    ap.add_argument("--chunk-min-seconds", type=float, default=None)
    ap.add_argument("--chunk-max-seconds", type=float, default=None)
    ap.add_argument("--token-duration-seconds", type=float, default=None,
                    help="approximate token end extension used by this Parakeet adapter")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    _apply_project_profile(args, ap)

    audio, audio_metadata = load_source_mono_audio(
        args.wav, target_sample_rate=args.sample_rate_hz,
        channel_index=args.channel, downmix=args.downmix,
        audio_stream_index=args.audio_stream_index,
        time_offset_seconds=args.time_offset_seconds
    )

    if args.words:
        word_backend = "precomputed_words"
    elif args.alignment:
        word_backend = "whisperx_alignment"
    elif args.asr_dir:
        word_backend = "sherpa_parakeet"
    else:
        word_backend = args.asr_backend

    try:
        transcript = create_word_transcript(
            word_backend,
            audio=audio,
            sample_rate=args.sample_rate_hz,
            words_path=args.words,
            alignment_path=args.alignment,
            model_path=args.asr_dir,
            language=getattr(args, "source_language", None),
            num_threads=args.threads,
            chunk_min_seconds=args.chunk_min_seconds,
            chunk_max_seconds=args.chunk_max_seconds,
            token_duration_seconds=args.token_duration_seconds,
            model_id=getattr(args, "asr_model_id", None),
            revision=getattr(args, "asr_revision", None),
        )
    except AdapterError as exc:
        ap.error(str(exc))
    words = transcript.to_mappings()
    turns = [t for t in turns_from_words(words, args.pause, args.split_on_punctuation)
             if t[1] - t[0] >= args.min_seconds]
    if not turns:
        ap.error("No usable speech turns were produced. Check the audio channel, ASR/alignment input, and segmentation settings.")

    try:
        embedding_adapter = create_embedding_adapter(
            getattr(args, "embedding_backend", "sherpa_onnx"),
            model_path=args.model,
            num_threads=args.threads,
            sample_rate=args.sample_rate_hz,
            model_id=getattr(args, "embedding_model_id", None),
            revision=getattr(args, "embedding_revision", None),
        )
    except AdapterError as exc:
        ap.error(str(exc))
    emb = np.stack([
        embedding_adapter.embed(audio, start, end, sample_rate=args.sample_rate_hz)
        for start, end in turns
    ])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = args.project_id or Path(args.wav).stem
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-") or "scene"
    model = Path(args.model).stem
    (out / f"{name}_words.json").write_text(json.dumps(words, ensure_ascii=False, indent=1), encoding="utf-8")
    run_manifest = {
        "project_id": args.project_id,
        "config_path": str(args.config) if args.config else None,
        "source_audio": audio_metadata,
        "asr": {
            "backend": transcript.model.backend,
            "model_id": transcript.model.model_id,
            "revision": transcript.model.revision,
            "source_kind": transcript.source_kind,
            "timing_quality": transcript.timing_quality,
            "language": getattr(args, "source_language", None),
            "metadata": dict(transcript.metadata),
            "model_or_alignment": args.asr_dir or args.alignment or args.words,
        },
        "speaker_embedding_model": model,
        "speaker_embedding": {
            "backend": embedding_adapter.model.backend,
            "model_id": embedding_adapter.model.model_id,
            "revision": embedding_adapter.model.revision,
            "model_path": Path(args.model).name,
        },
        "segmentation": {"pause_seconds": args.pause, "punctuation_enabled": args.split_on_punctuation,
                         "minimum_turn_seconds": args.min_seconds},
        "clustering": {"thresholds": args.thresholds, "short_turn_seconds": args.short_seconds},
        "parakeet_chunking": {"minimum_chunk_seconds": args.chunk_min_seconds,
                              "maximum_chunk_seconds": args.chunk_max_seconds,
                              "approximate_token_duration_seconds": args.token_duration_seconds}
                           if word_backend == "sherpa_parakeet" else None,
        "threads": args.threads,
    }
    (out / f"{name}_{model}_run_manifest.json").write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for threshold in args.thresholds:
        durations = np.array([e - s for s, e in turns])
        labels, sims = cluster_two_stage(emb, durations, threshold, args.short_seconds)
        path = out / f"{name}_{model}_t{int(round(threshold * 100)):03d}.rttm"
        rttm_rows = []
        for (start, end), label in zip(turns, labels):
            source_start, _ = map_interval_to_source_timeline(start, end, audio_metadata)
            rttm_rows.append(
                f"SPEAKER {name} 1 {source_start:.3f} {end - start:.3f} "
                f"<NA> <NA> speaker_{label} <NA> <NA>\n"
            )
        path.write_text("".join(rttm_rows), encoding="utf-8")
        with path.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["start", "end", "group", "low_confidence", "similarity_to_group"])
            for (start, end), label, sim in zip(turns, labels, sims):
                source_start, source_end = map_interval_to_source_timeline(start, end, audio_metadata)
                w.writerow([f"{source_start:.3f}", f"{source_end:.3f}", f"speaker_{label}",
                            int(end - start < args.short_seconds), f"{sim:.3f}"])
        print(f"turns={len(turns)} threshold={threshold} speakers={len(set(labels))} -> {path}")


if __name__ == "__main__":
    main()
