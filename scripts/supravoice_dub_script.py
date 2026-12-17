#!/usr/bin/env python3
"""Per-scene dub script with character names, and a registry that remembers voices between scenes.

scan   : transcribe a scene, cut it into turns, group turns by voice, name groups that match
         the registry, and write <scene>_dub_script.csv and <scene>_groups.csv.
enroll : after you check <scene>_groups.csv, tell the registry which group is which character.

    python scripts/supravoice_dub_script.py scan --wav path\\to\\scene.wav --scene scene_001 ^
        --asr-dir path\\to\\parakeet_model --model path\\to\\speaker_model.onnx --out output\\dialogue ^
        --channel 2 --speaker-catalog reference\\speaker_catalog.json
    python scripts/supravoice_dub_script.py enroll --scene scene_001 --out output\\dialogue ^
        --name "speaker_3=donovan" --speaker-catalog reference\\speaker_catalog.json

For multi-channel media, select a zero-based channel with --channel or explicitly use --downmix mean.
Registry matching is disabled unless a project-calibrated --match-score is supplied.

Registry file: <out>/registry.json. It works only with the voice model it was built with.
"""
import argparse, csv, json
from pathlib import Path

import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from supravoice.media import load_source_mono_audio, map_interval_to_source_timeline
from supravoice.clustering import cluster_two_stage
from supravoice.embeddings import extract_embedding as embed
from supravoice.segmentation import turns_from_words
from supravoice.speakers import add_canonical_speaker_ids, load_speaker_catalog, resolve_speaker_label
from supravoice.transcripts import apply_corrections, load_correction_manifest
from supravoice.project import ProjectConfigError, load_project_profile

import numpy as np

try:
    from .supravoice_word_turn_diarize import parakeet_words, whisperx_words
except ImportError:
    from supravoice_word_turn_diarize import parakeet_words, whisperx_words

THRESHOLD, PAUSE, MIN_SECONDS, SHORT_SECONDS = 0.75, 0.3, 0.3, 0.8   # grouping, same as the blind test
MIN_GROUP_SECONDS = 4.0   # groups with less speech are too unreliable to name or to enroll


def text_of(words, start, end):
    return " ".join(w["word"] for w in words if start - 0.05 <= w["start"] < end + 0.05)


def unit(v):
    return v / np.linalg.norm(v)


def scan(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    audio, audio_metadata = load_source_mono_audio(
        args.wav, target_sample_rate=args.sample_rate_hz,
        channel_index=args.channel, downmix=args.downmix,
        audio_stream_index=args.audio_stream_index,
        time_offset_seconds=args.time_offset_seconds
    )
    if args.words:
        word_data = json.loads(Path(args.words).read_text(encoding="utf-8-sig"))
        words = word_data.get("words", word_data) if isinstance(word_data, dict) else word_data
    elif args.alignment:
        words = whisperx_words(args.alignment)
    else:
        if not 0 < args.chunk_min_seconds < args.chunk_max_seconds:
            raise SystemExit("--chunk-min-seconds must be positive and smaller than --chunk-max-seconds")
        if args.token_duration_seconds <= 0:
            raise SystemExit("--token-duration-seconds must be positive")
        words = parakeet_words(
            audio, args.asr_dir, args.threads, args.chunk_min_seconds,
            args.chunk_max_seconds, args.token_duration_seconds
        )
        (out / f"{args.scene}_words.json").write_text(json.dumps(words, ensure_ascii=False, indent=1), encoding="utf-8")
    turns = [t for t in turns_from_words(
        list(words), args.pause, args.split_on_punctuation
    ) if t[1] - t[0] >= args.min_turn_seconds]
    if not turns:
        raise SystemExit("No usable speech turns were produced. Check the source channel, ASR input, and segmentation settings.")
    import sherpa_onnx
    ex = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=args.model, num_threads=args.threads))
    model_name = Path(args.model).stem
    emb = np.stack([embed(ex, audio, s, e, sample_rate=args.sample_rate_hz) for s, e in turns])
    dur = np.array([e - s for s, e in turns])
    groups, sims = cluster_two_stage(emb, dur, args.threshold, args.short_turn_seconds)

    registry_path = out / "registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.exists() else None
    if registry and registry["model"] != model_name:
        raise SystemExit(f"registry was built with {registry['model']}, not {model_name}")

    centroids, group_rows, name_of = {}, [], {}
    for k in sorted(set(groups)):
        idx = np.where(groups == k)[0]
        seconds = float(dur[idx].sum())
        c = unit((emb[idx] * dur[idx][:, None]).sum(axis=0))
        centroids[f"speaker_{k}"] = {"centroid": c.tolist(), "seconds": seconds}
        best, score = "", 0.0
        if registry and args.match_score is not None:
            scored = {n: float(c @ np.array(v["centroid"])) for n, v in registry["characters"].items()}
            if scored:
                best, score = max(scored.items(), key=lambda kv: kv[1])
        if seconds < args.min_group_seconds:
            verdict = "too little speech"
        elif registry and args.match_score is not None and score >= args.match_score:
            verdict, name_of[k] = best, best
        else:
            verdict = "unknown"
        group_rows.append([f"speaker_{k}", len(idx), f"{seconds:.1f}", verdict, best, f"{score:.2f}"])

    (out / f"{args.scene}_centroids.json").write_text(
        json.dumps({"model": model_name, "scene": args.scene, "groups": centroids}), encoding="utf-8")
    run_manifest = {
        "project_id": args.project_id,
        "scene_id": args.scene,
        "config_path": str(args.config) if args.config else None,
        "source_audio": audio_metadata,
        "asr": {"backend": "Parakeet/sherpa-onnx" if args.asr_dir else
                "WhisperX alignment" if args.alignment else "precomputed word timestamps",
                "model_path": args.asr_dir, "alignment_path": args.alignment,
                "words_path": args.words},
        "speaker_embedding_model": model_name,
        "segmentation": {"pause_seconds": args.pause, "minimum_turn_seconds": args.min_turn_seconds,
                         "split_on_punctuation": args.split_on_punctuation},
        "clustering": {"threshold": args.threshold, "short_turn_seconds": args.short_turn_seconds},
        "identity_matching": {"match_score_threshold": args.match_score,
                              "minimum_group_seconds": args.min_group_seconds},
        "parakeet_chunking": {"minimum_chunk_seconds": args.chunk_min_seconds,
                              "maximum_chunk_seconds": args.chunk_max_seconds,
                              "approximate_token_duration_seconds": args.token_duration_seconds}
                           if args.asr_dir else None,
        "registry": str(registry_path) if registry else None,
        "correction_manifest": str(args.corrections) if args.corrections else None,
        "speaker_catalog": str(args.speaker_catalog) if args.speaker_catalog else None,
    }
    (out / f"{args.scene}_run_manifest.json").write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (out / f"{args.scene}_groups.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "turns", "seconds", "character", "closest_in_registry", "closest_score"])
        w.writerows(group_rows)

    # Keep the generated transcript independent from any particular title or scene.
    dub_rows = []
    for i, ((start, end), group_id) in enumerate(zip(turns, groups), 1):
        source_start, source_end = map_interval_to_source_timeline(start, end, audio_metadata)
        dub_rows.append({
            "line_id": f"{args.scene}_L{i:03d}",
            "start": f"{source_start:.2f}",
            "end": f"{source_end:.2f}",
            "group": f"speaker_{group_id}",
            "character": name_of.get(group_id, ""),
            "low_confidence": int(end - start < args.short_turn_seconds),
            "text": text_of(words, start, end),
        })

    if args.corrections:
        correction_manifest = load_correction_manifest(args.corrections)
        dub_rows, correction_report = apply_corrections(
            dub_rows, correction_manifest, scene_id=args.scene
        )
        print("Transcript correction report: " + json.dumps(correction_report, ensure_ascii=False))

    if args.speaker_catalog:
        speaker_catalog = load_speaker_catalog(args.speaker_catalog)
        dub_rows = add_canonical_speaker_ids(dub_rows, speaker_catalog, label_field="character")

    dub_fields = ["line_id", "start", "end", "group", "character", "low_confidence", "text"]
    if args.corrections:
        dub_fields += ["source_text", "corrected_text", "correction_status"]
    if args.speaker_catalog:
        dub_fields += ["speaker_id", "canonical_display_name", "speaker_identity_status"]
    with (out / f"{args.scene}_dub_script.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=dub_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(dub_rows)

    print(f"{len(turns)} lines, {len(set(groups))} groups, {len(name_of)} named from the registry")
    print(f"check {out / (args.scene + '_groups.csv')}, then run `enroll` for groups you want to remember")


def enroll(args):
    out = Path(args.out)
    scene = json.loads((out / f"{args.scene}_centroids.json").read_text(encoding="utf-8"))
    registry_path = out / "registry.json"
    registry = (json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.exists()
                else {"model": scene["model"], "characters": {}})
    if registry["model"] != scene["model"]:
        raise SystemExit(f"registry was built with {registry['model']}, not {scene['model']}")
    speaker_catalog = load_speaker_catalog(args.speaker_catalog) if args.speaker_catalog else None
    for pair in args.name:
        group, name = (x.strip() for x in pair.split("=", 1))
        if speaker_catalog:
            canonical = resolve_speaker_label(name, speaker_catalog)
            if canonical is None:
                raise SystemExit(
                    f"{name!r} is not in the speaker catalog. Add a canonical speaker_id before enrolling it."
                )
            name = canonical["display_name"]
        g = scene["groups"].get(group)
        if g is None:
            raise SystemExit(f"{group} is not in {args.scene}")
        if g["seconds"] < args.min_group_seconds:
            print(f"skipped {group}: only {g['seconds']:.1f} s of speech")
            continue
        entry = registry["characters"].setdefault(name, {"centroid": g["centroid"], "seconds": 0.0, "scenes": []})
        total = entry["seconds"] + g["seconds"]
        merged = unit(np.array(entry["centroid"]) * entry["seconds"] + np.array(g["centroid"]) * g["seconds"]) \
            if entry["seconds"] else np.array(g["centroid"])
        entry.update(centroid=merged.tolist(), seconds=total)
        if args.scene not in entry["scenes"]:
            entry["scenes"].append(args.scene)
        print(f"{name}: {total:.0f} s from scenes {entry['scenes']}")
    registry_path.write_text(json.dumps(registry), encoding="utf-8")


def _apply_project_profile(args, parser):
    """Resolve generic scan defaults from an optional project.json profile."""
    args.project_id = None
    if args.config:
        try:
            profile = load_project_profile(args.config)
        except ProjectConfigError as exc:
            parser.error(str(exc))
        data = profile.data
        args.project_id = profile.project_id
        embedding_backend = data["speaker_embedding"]["backend"]
        if embedding_backend != "sherpa_onnx":
            parser.error(
                f"Speaker embedding backend {embedding_backend!r} is not implemented by this CLI. "
                "Currently supported: sherpa_onnx."
            )
        if args.wav is None:
            args.wav = str(profile.source_media_path)
        if args.scene is None:
            args.scene = profile.project_id
        if args.model is None:
            args.model = str(profile.embedding_model_path)
        if args.out is None:
            args.out = str(profile.output_dir)

        audio_options = profile.audio_loader_kwargs
        if args.channel is None and args.downmix is None:
            args.channel = audio_options.get("channel_index")
            args.downmix = audio_options.get("downmix")
        if args.audio_stream_index is None:
            args.audio_stream_index = audio_options.get("audio_stream_index")
        if args.time_offset_seconds is None:
            args.time_offset_seconds = audio_options.get("time_offset_seconds", 0.0)
        args.sample_rate_hz = data["audio"].get("sample_rate_hz", 16000)

        asr_config = data["asr"]
        if args.sample_rate_hz != 16000:
            parser.error("The current sherpa_onnx speaker embedding adapter requires 16000 Hz input audio.")
        if asr_config.get("backend") == "sherpa_parakeet" and args.sample_rate_hz != 16000:
            parser.error("The current Parakeet adapter requires 16000 Hz input audio.")
        if not any((args.asr_dir, args.alignment, args.words)):
            backend = asr_config["backend"]
            if backend == "sherpa_parakeet":
                model_path = asr_config.get("model_path")
                if not model_path:
                    parser.error("project asr.model_path is required for sherpa_parakeet")
                args.asr_dir = str(profile.resolve_path(model_path))
            elif backend == "whisperx_alignment":
                alignment_path = asr_config.get("alignment_path")
                if not alignment_path:
                    parser.error("project asr.alignment_path is required for whisperx_alignment")
                args.alignment = str(profile.resolve_path(alignment_path))
            elif backend == "precomputed_words":
                words_path = asr_config.get("words_path")
                if not words_path:
                    parser.error("project asr.words_path is required for precomputed_words")
                args.words = str(profile.resolve_path(words_path))
            else:
                parser.error(
                    f"ASR backend {backend!r} is not supported by this scan adapter. "
                    "Supported backends: sherpa_parakeet, whisperx_alignment, precomputed_words."
                )

        segmentation = data["diarization"]["segmentation"]
        clustering = data["diarization"]["clustering"]
        registry = data["diarization"].get("registry") or {}
        args.pause = args.pause if args.pause is not None else segmentation.get("pause_seconds", PAUSE)
        args.min_turn_seconds = (args.min_turn_seconds if args.min_turn_seconds is not None
                                 else segmentation.get("min_turn_seconds", MIN_SECONDS))
        args.split_on_punctuation = (args.split_on_punctuation if args.split_on_punctuation is not None
                                     else segmentation.get("split_on_punctuation", True))
        args.short_turn_seconds = (args.short_turn_seconds if args.short_turn_seconds is not None
                                   else clustering.get("short_turn_seconds", SHORT_SECONDS))
        args.threshold = (args.threshold if args.threshold is not None
                          else clustering.get("distance_threshold", THRESHOLD))
        args.min_group_seconds = (args.min_group_seconds if args.min_group_seconds is not None
                                  else registry.get("min_group_seconds", MIN_GROUP_SECONDS))
        args.match_score = (args.match_score if args.match_score is not None
                            else registry.get("match_score_threshold"))
        if args.corrections is None:
            correction_path = data.get("transcripts", {}).get("corrections_manifest")
            if correction_path:
                args.corrections = str(profile.resolve_path(correction_path))
        if args.speaker_catalog is None:
            catalog_path = registry.get("speaker_catalog")
            if catalog_path:
                args.speaker_catalog = str(profile.resolve_path(catalog_path))
        asr_chunking = asr_config.get("chunking", {})
        args.chunk_min_seconds = (args.chunk_min_seconds if args.chunk_min_seconds is not None
                                  else asr_chunking.get("min_seconds", 18.0))
        args.chunk_max_seconds = (args.chunk_max_seconds if args.chunk_max_seconds is not None
                                  else asr_chunking.get("max_seconds", 28.0))
        args.token_duration_seconds = (args.token_duration_seconds if args.token_duration_seconds is not None
                                       else asr_chunking.get("token_duration_seconds", 0.16))
    else:
        args.sample_rate_hz = 16000
        args.audio_stream_index = args.audio_stream_index
        args.time_offset_seconds = args.time_offset_seconds if args.time_offset_seconds is not None else 0.0
        args.pause = args.pause if args.pause is not None else PAUSE
        args.min_turn_seconds = args.min_turn_seconds if args.min_turn_seconds is not None else MIN_SECONDS
        args.split_on_punctuation = args.split_on_punctuation if args.split_on_punctuation is not None else True
        args.short_turn_seconds = args.short_turn_seconds if args.short_turn_seconds is not None else SHORT_SECONDS
        args.threshold = args.threshold if args.threshold is not None else THRESHOLD
        args.min_group_seconds = args.min_group_seconds if args.min_group_seconds is not None else MIN_GROUP_SECONDS
        args.chunk_min_seconds = args.chunk_min_seconds if args.chunk_min_seconds is not None else 18.0
        args.chunk_max_seconds = args.chunk_max_seconds if args.chunk_max_seconds is not None else 28.0
        args.token_duration_seconds = args.token_duration_seconds if args.token_duration_seconds is not None else 0.16

    missing = [name for name in ("wav", "scene", "model", "out") if getattr(args, name) is None]
    if missing:
        parser.error("Without --config, these scan arguments are required: " + ", ".join("--" + x for x in missing))
    if not any((args.asr_dir, args.alignment, args.words)):
        parser.error("Specify one of --asr-dir, --alignment, or --words (or configure an ASR backend in --config).")
    if args.asr_dir and not (0 < args.chunk_min_seconds < args.chunk_max_seconds):
        parser.error("--chunk-min-seconds must be positive and smaller than --chunk-max-seconds")
    if args.asr_dir and args.token_duration_seconds <= 0:
        parser.error("--token-duration-seconds must be positive")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--config", help="optional universal project.json profile")
    s.add_argument("--wav", help="source audio file (overrides project profile)")
    s.add_argument("--scene", help="scene identifier (defaults to project_id)")
    s.add_argument("--model", help="speaker embedding model path")
    s.add_argument("--out", help="output directory")
    word_source = s.add_mutually_exclusive_group(required=False)
    word_source.add_argument("--asr-dir", help="Parakeet model folder")
    word_source.add_argument("--alignment", help="WhisperX alignment JSON")
    word_source.add_argument("--words", help="precomputed word timestamps JSON")
    s.add_argument("--corrections", help="optional version-1 JSON correction manifest keyed by line_id")
    s.add_argument("--speaker-catalog", help="optional canonical speaker-ID catalog JSON")
    channel_policy = s.add_mutually_exclusive_group(required=False)
    channel_policy.add_argument("--channel", type=int, help="zero-based channel to select from a multi-channel source")
    channel_policy.add_argument("--downmix", choices=["mean"], help="explicitly average all source channels")
    s.add_argument("--audio-stream-index", type=int, help="absolute ffprobe stream index for media with multiple audio tracks")
    s.add_argument("--time-offset-seconds", type=float, default=None,
                   help="additional offset from the extracted audio timeline to the original media timeline")
    s.add_argument("--pause", type=float, default=None, help="minimum pause separating utterances")
    s.add_argument("--min-turn-seconds", type=float, default=None)
    punctuation = s.add_mutually_exclusive_group(required=False)
    punctuation.add_argument("--split-on-punctuation", dest="split_on_punctuation", action="store_true")
    punctuation.add_argument("--no-punctuation", dest="split_on_punctuation", action="store_false")
    s.set_defaults(split_on_punctuation=None)
    s.add_argument("--short-turn-seconds", type=float, default=None)
    s.add_argument("--threshold", type=float, default=None, help="voice-cluster distance threshold")
    s.add_argument("--min-group-seconds", type=float, default=None)
    s.add_argument("--match-score", type=float, default=None,
                   help="optional calibrated registry match threshold; omitted means do not auto-name groups")
    s.add_argument("--chunk-min-seconds", type=float, default=None)
    s.add_argument("--chunk-max-seconds", type=float, default=None)
    s.add_argument("--token-duration-seconds", type=float, default=None)
    s.add_argument("--threads", type=int, default=4)
    e = sub.add_parser("enroll")
    e.add_argument("--scene", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--name", action="append", required=True, metavar="GROUP=CHARACTER")
    e.add_argument("--speaker-catalog", help="optional canonical speaker-ID catalog JSON")
    e.add_argument("--min-group-seconds", type=float, default=MIN_GROUP_SECONDS)
    args = ap.parse_args()
    if args.cmd == "scan":
        _apply_project_profile(args, ap)
        scan(args)
    else:
        if args.speaker_catalog is None:
            args.min_group_seconds = args.min_group_seconds or MIN_GROUP_SECONDS
        enroll(args)


if __name__ == "__main__":
    main()
