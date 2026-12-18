#!/usr/bin/env python3
"""Per-scene dub script with character names, and a registry that remembers voices between scenes.

scan   : transcribe a scene, cut it into turns, group turns by voice, name groups that match
         the registry, and write <scene>_dub_script.csv and <scene>_groups.csv.
enroll : after you check the review clips/groups, assign one or more groups to a character.

    python scripts/supravoice_dub_script.py scan --config project.json --scene scene_001
    python scripts/supravoice_dub_script.py enroll --config project.json --scene scene_001 \
        --name "speaker_3+speaker_8=donovan"

For multi-channel media, select a zero-based channel with --channel or explicitly use --downmix mean.
Registry matching is disabled unless a project-calibrated --match-score is supplied.

Registry file: <out>/registry.json. It works only with the voice model it was built with.
"""
import argparse, csv, json, re
from pathlib import Path

import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from supravoice.media import load_source_mono_audio, map_interval_to_source_timeline
from supravoice.clustering import cluster_two_stage
from supravoice.adapters import AdapterError, create_embedding_adapter, create_word_transcript
from supravoice.segmentation import turns_from_words
from supravoice.speakers import add_canonical_speaker_ids, load_speaker_catalog, resolve_speaker_label
from supravoice.transcripts import TranscriptError, apply_corrections, load_correction_manifest
from supravoice.project import ProjectConfigError, load_project_profile
from supravoice.registry import (
    SpeakerRegistryError,
    model_profile_from_project_config,
    save_speaker_registry,
)
from supravoice.registry_pipeline import (
    combine_group_embeddings,
    enroll_group_embedding,
    load_or_create_registry,
    match_group_embedding,
)

import numpy as np

THRESHOLD, PAUSE, MIN_SECONDS, SHORT_SECONDS = 0.75, 0.3, 0.3, 0.8   # grouping, same as the blind test
MIN_GROUP_SECONDS = 4.0   # groups with less speech are too unreliable to name or to enroll


def text_of(words, start, end):
    return " ".join(
        str(w.get("word", w.get("text", "")))
        for w in words
        if start - 0.05 <= float(w["start"]) < end + 0.05
    )


def unit(v):
    return v / np.linalg.norm(v)


def scan(args):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", str(args.scene)):
        raise SystemExit("Scene ID must use 1-64 letters, digits, dots, underscores or hyphens.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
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
        word_backend = getattr(args, "asr_backend", None)
        if word_backend not in {"sherpa_parakeet", "whisperx_alignment", "precomputed_words"}:
            raise SystemExit(
                "No supported word source was configured. Choose Parakeet, a WhisperX alignment, "
                "or precomputed word timestamps."
            )

    if word_backend == "sherpa_parakeet":
        if not 0 < args.chunk_min_seconds < args.chunk_max_seconds:
            raise SystemExit("--chunk-min-seconds must be positive and smaller than --chunk-max-seconds")
        if args.token_duration_seconds <= 0:
            raise SystemExit("--token-duration-seconds must be positive")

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
        raise SystemExit(str(exc)) from exc

    words = transcript.to_mappings()
    (out / f"{args.scene}_words.json").write_text(
        json.dumps(words, ensure_ascii=False, indent=1), encoding="utf-8"
    )


    turns = [t for t in turns_from_words(
        list(words), args.pause, args.split_on_punctuation
    ) if t[1] - t[0] >= args.min_turn_seconds]
    if not turns:
        raise SystemExit(
            "No usable speech turns were produced. Check the source channel, ASR input, and segmentation settings."
        )

    embedding_backend = getattr(args, "embedding_backend", "sherpa_onnx")
    try:
        embedding_adapter = create_embedding_adapter(
            embedding_backend,
            model_path=args.model,
            num_threads=args.threads,
            sample_rate=args.sample_rate_hz,
            model_id=getattr(args, "embedding_model_id", None),
            revision=getattr(args, "embedding_revision", None),
        )
    except AdapterError as exc:
        raise SystemExit(str(exc)) from exc
    model_name = Path(args.model).stem
    embeddings = np.stack([
        embedding_adapter.embed(
            audio, start, end, sample_rate=args.sample_rate_hz
        )
        for start, end in turns
    ])
    durations = np.asarray([end - start for start, end in turns], dtype=np.float64)
    groups, turn_similarities = cluster_two_stage(
        embeddings, durations, args.threshold, args.short_turn_seconds
    )

    model_profile = getattr(args, "model_profile", None)
    registry_v2_path = Path(args.speaker_registry) if getattr(args, "speaker_registry", None) else None
    registry_v2 = None
    legacy_registry = None
    if registry_v2_path is not None:
        if model_profile is None:
            raise SystemExit("Registry v2 requires --config so model identity and preprocessing can be verified.")
        try:
            registry_v2 = load_or_create_registry(registry_v2_path, model_profile=model_profile)
        except SpeakerRegistryError as exc:
            raise SystemExit(str(exc)) from exc
    else:
        # Backward-compatible research path for older outputs. New project profiles
        # always use the model-aware registry v2 path above.
        legacy_path = out / "registry.json"
        if legacy_path.is_file():
            legacy_registry = json.loads(legacy_path.read_text(encoding="utf-8"))

    speaker_catalog = load_speaker_catalog(args.speaker_catalog) if args.speaker_catalog else None
    centroids, group_rows, name_of = {}, [], {}
    speaker_ids_of, identity_status_of, match_details_of = {}, {}, {}

    for cluster_id in sorted(set(groups.tolist())):
        indices = np.where(groups == cluster_id)[0]
        total_seconds = float(durations[indices].sum())
        weighted = (embeddings[indices] * durations[indices][:, None]).sum(axis=0)
        centroid = unit(weighted)
        group_name = f"speaker_{cluster_id}"

        source_segments = []
        for index in indices:
            source_start, source_end = map_interval_to_source_timeline(
                turns[index][0], turns[index][1], audio_metadata
            )
            source_segments.append({
                "start_seconds": round(source_start, 4),
                "end_seconds": round(source_end, 4),
            })
        centroids[group_name] = {
            "centroid": centroid.tolist(),
            "seconds": total_seconds,
            "turn_count": int(len(indices)),
            "segments": source_segments,
        }

        match = {
            "status": "not_enrolled",
            "speaker_id": None,
            "display_name": None,
            "top_candidate_id": None,
            "top_candidate_name": None,
            "top_score": None,
            "runner_up_score": None,
            "margin": None,
            "candidates": [],
        }
        if total_seconds < args.min_group_seconds:
            match["status"] = "too_little_speech"
        elif registry_v2 is not None:
            try:
                match = match_group_embedding(
                    registry_v2, centroid,
                    duration_seconds=total_seconds,
                    model_profile=model_profile,
                    minimum_group_seconds=args.min_group_seconds,
                    similarity_threshold=args.match_score,
                    minimum_margin=args.minimum_margin,
                )
            except SpeakerRegistryError as exc:
                raise SystemExit(str(exc)) from exc
            if match["status"] == "matched":
                # If a catalogue is configured, it must agree with the registry's
                # canonical ID. A display-name collision must never rename a speaker.
                if speaker_catalog is not None:
                    canonical = resolve_speaker_label(match["display_name"], speaker_catalog)
                    if canonical is None or canonical["speaker_id"] != match["speaker_id"]:
                        match["status"] = "catalog_mismatch"
                        match["speaker_id"] = None
                        match["display_name"] = None
                if match["status"] == "matched":
                    speaker_ids_of[group_name] = match["speaker_id"]
                    name_of[group_name] = match["display_name"]
        elif legacy_registry is not None:
            scored = {
                name: float(centroid @ np.asarray(record["centroid"], dtype=np.float64))
                for name, record in legacy_registry["characters"].items()
            }
            if scored:
                best_name, best_score = max(scored.items(), key=lambda item: item[1])
                match.update({
                    "top_candidate_name": best_name,
                    "top_score": best_score,
                    "margin": None,
                })
                if args.match_score is not None and best_score >= args.match_score:
                    match["status"] = "matched_legacy"
                    match["display_name"] = best_name
                    name_of[group_name] = best_name
                elif args.match_score is None:
                    match["status"] = "uncalibrated"
                else:
                    match["status"] = "unknown"

        identity_status_of[group_name] = match["status"]
        match_details_of[group_name] = match
        group_rows.append({
            "group": group_name,
            "turns": int(len(indices)),
            "seconds": f"{total_seconds:.2f}",
            "character": name_of.get(group_name, ""),
            "speaker_id": speaker_ids_of.get(group_name, ""),
            "identity_status": match["status"],
            "closest_in_registry": match.get("top_candidate_name") or "",
            "closest_score": "" if match.get("top_score") is None else f"{match['top_score']:.4f}",
            "runner_up_score": "" if match.get("runner_up_score") is None else f"{match['runner_up_score']:.4f}",
            "margin": "" if match.get("margin") is None else f"{match['margin']:.4f}",
        })

    centroid_manifest = {
        "scene": args.scene,
        "source_asset": str(Path(args.wav).expanduser().resolve()),
        "model": model_name,
        "model_profile": model_profile,
        "timeline_offset_seconds": audio_metadata.get("timeline_offset_seconds", 0.0),
        "groups": centroids,
    }
    (out / f"{args.scene}_centroids.json").write_text(
        json.dumps(centroid_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    run_manifest = {
        "project_id": args.project_id,
        "scene_id": args.scene,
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
            "model_path": args.asr_dir,
            "alignment_path": args.alignment,
            "words_path": args.words,
        },
        "speaker_embedding": model_profile or {
            "backend": embedding_adapter.model.backend,
            "model_id": embedding_adapter.model.model_id,
            "revision": embedding_adapter.model.revision,
            "model_path": model_name,
        },
        "segmentation": {
            "pause_seconds": args.pause,
            "minimum_turn_seconds": args.min_turn_seconds,
            "split_on_punctuation": args.split_on_punctuation,
        },
        "clustering": {
            "threshold": args.threshold,
            "short_turn_seconds": args.short_turn_seconds,
        },
        "identity_matching": {
            "registry_format": "v2" if registry_v2_path else "legacy" if legacy_registry else None,
            "registry_path": str(registry_v2_path) if registry_v2_path else (
                str(out / "registry.json") if legacy_registry else None
            ),
            "match_score_threshold": args.match_score,
            "minimum_margin": args.minimum_margin,
            "minimum_group_seconds": args.min_group_seconds,
        },
        "parakeet_chunking": {
            "minimum_chunk_seconds": args.chunk_min_seconds,
            "maximum_chunk_seconds": args.chunk_max_seconds,
            "approximate_token_duration_seconds": args.token_duration_seconds,
        } if word_backend == "sherpa_parakeet" else None,
        "correction_manifest": str(args.corrections) if args.corrections else None,
        "speaker_catalog": str(args.speaker_catalog) if args.speaker_catalog else None,
    }
    (out / f"{args.scene}_run_manifest.json").write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    group_fields = [
        "group", "turns", "seconds", "character", "speaker_id", "identity_status",
        "closest_in_registry", "closest_score", "runner_up_score", "margin",
    ]
    with (out / f"{args.scene}_groups.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=group_fields)
        writer.writeheader()
        writer.writerows(group_rows)

    dub_rows = []
    for index, ((start, end), cluster_id) in enumerate(zip(turns, groups), 1):
        group_name = f"speaker_{cluster_id}"
        source_start, source_end = map_interval_to_source_timeline(start, end, audio_metadata)
        identity = match_details_of[group_name]
        dub_rows.append({
            "line_id": f"{args.scene}_L{index:03d}",
            "start": f"{source_start:.2f}",
            "end": f"{source_end:.2f}",
            "group": group_name,
            "character": name_of.get(group_name, ""),
            "speaker_id": speaker_ids_of.get(group_name, ""),
            "speaker_identity_status": identity_status_of[group_name],
            "speaker_candidate_id": identity.get("top_candidate_id") or "",
            "speaker_candidate_name": identity.get("top_candidate_name") or "",
            "speaker_similarity": "" if identity.get("top_score") is None else f"{identity['top_score']:.4f}",
            "speaker_margin": "" if identity.get("margin") is None else f"{identity['margin']:.4f}",
            "source_language": getattr(args, "source_language", None) or "",
            "timestamp_source": transcript.source_kind,
            "timing_quality": transcript.timing_quality,
            "asr_backend": transcript.model.backend,
            "asr_model_id": transcript.model.model_id,
            "low_confidence": int(end - start < args.short_turn_seconds),
            "text": text_of(words, start, end),
        })

    correction_report = None
    if args.corrections:
        correction_manifest = load_correction_manifest(args.corrections)
        dub_rows, correction_report = apply_corrections(
            dub_rows, correction_manifest, scene_id=args.scene
        )
        print("Transcript correction report: " + json.dumps(correction_report, ensure_ascii=False))

    if args.speaker_catalog and registry_v2 is None:
        dub_rows = add_canonical_speaker_ids(dub_rows, speaker_catalog, label_field="character")

    dub_fields = [
        "line_id", "start", "end", "group", "character", "speaker_id",
        "speaker_identity_status", "speaker_candidate_id", "speaker_candidate_name",
        "speaker_similarity", "speaker_margin", "source_language", "timestamp_source",
        "timing_quality", "asr_backend", "asr_model_id", "low_confidence", "text",
    ]
    if args.corrections:
        dub_fields += ["source_text", "corrected_text", "correction_status"]
    if args.speaker_catalog and registry_v2 is None:
        dub_fields += ["canonical_display_name"]
    with (out / f"{args.scene}_dub_script.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=dub_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(dub_rows)

    print(f"{len(turns)} lines, {len(set(groups))} groups, {len(name_of)} named from the registry")
    print(f"Dialogue script: {out / (args.scene + '_dub_script.csv')}")
    if registry_v2_path:
        print(f"Model-aware speaker registry: {registry_v2_path}")
        print("Human-review groups, then enroll approved identities with: enroll --config project.json --name GROUP=DISPLAY_NAME")
    else:
        print("Legacy research registry mode is active only for backward compatibility.")


def enroll_legacy(args):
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
        group_data = scene["groups"].get(group)
        if group_data is None:
            raise SystemExit(f"{group} is not in {args.scene}")
        if group_data["seconds"] < args.min_group_seconds:
            print(f"skipped {group}: only {group_data['seconds']:.1f} s of speech")
            continue
        entry = registry["characters"].setdefault(
            name, {"centroid": group_data["centroid"], "seconds": 0.0, "scenes": []}
        )
        total = entry["seconds"] + group_data["seconds"]
        merged = unit(
            np.asarray(entry["centroid"]) * entry["seconds"]
            + np.asarray(group_data["centroid"]) * group_data["seconds"]
        ) if entry["seconds"] else np.asarray(group_data["centroid"])
        entry.update(centroid=merged.tolist(), seconds=total)
        if args.scene not in entry["scenes"]:
            entry["scenes"].append(args.scene)
        print(f"{name}: {total:.0f} s from scenes {entry['scenes']}")
    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")


def enroll_v2(args):
    out = Path(args.out)
    centroids_path = out / f"{args.scene}_centroids.json"
    if not centroids_path.is_file():
        raise SystemExit(f"Scene centroid file not found: {centroids_path}")
    scene = json.loads(centroids_path.read_text(encoding="utf-8"))
    model_profile = args.model_profile
    if not isinstance(scene.get("model_profile"), dict):
        raise SystemExit("Scene centroids lack model_profile metadata. Re-run scan with --config before enrollment.")
    if scene["model_profile"] != model_profile:
        raise SystemExit(
            "The scene centroids were generated with a different model/preprocessing profile. "
            "Re-run scan with the current project.json before enrolling."
        )
    if not args.speaker_catalog:
        raise SystemExit("Registry v2 enrollment requires a project speaker catalog with canonical speaker IDs.")
    try:
        speaker_catalog = load_speaker_catalog(args.speaker_catalog)
        registry = load_or_create_registry(args.speaker_registry, model_profile=model_profile)
    except (TranscriptError, SpeakerRegistryError, OSError) as exc:
        raise SystemExit(str(exc)) from exc

    used_group_ids: set[str] = set()
    for pair in args.name:
        if "=" not in pair:
            raise SystemExit(
                f"Invalid enrollment mapping {pair!r}; expected GROUP[+GROUP...]=DISPLAY_NAME."
            )
        group_expression, requested_label = (value.strip() for value in pair.split("=", 1))
        group_ids = [value.strip() for value in group_expression.split("+")]
        if (
            not group_ids
            or any(not value for value in group_ids)
            or len(set(group_ids)) != len(group_ids)
        ):
            raise SystemExit(f"Invalid group expression {group_expression!r}; use unique group IDs separated by '+'.")
        overlap = used_group_ids.intersection(group_ids)
        if overlap:
            raise SystemExit(
                "A group appears in more than one --name mapping: " + ", ".join(sorted(overlap))
            )
        used_group_ids.update(group_ids)

        source_groups = []
        for group in group_ids:
            group_data = scene["groups"].get(group)
            if group_data is None:
                raise SystemExit(f"{group} is not in {args.scene}")
            source_groups.append({
                "group_id": group,
                "embedding": group_data["centroid"],
                "duration_seconds": group_data["seconds"],
            })

        try:
            combined = combine_group_embeddings(source_groups)
        except SpeakerRegistryError as exc:
            raise SystemExit(str(exc)) from exc

        if combined["duration_seconds"] < args.min_group_seconds:
            print(
                f"skipped {combined['group_id']}: only "
                f"{combined['duration_seconds']:.1f} s of combined speech"
            )
            continue

        canonical = resolve_speaker_label(requested_label, speaker_catalog)
        if canonical is None:
            raise SystemExit(
                f"{requested_label!r} is not a unique alias in the project speaker catalog."
            )
        try:
            registry = enroll_group_embedding(
                registry,
                speaker_id=canonical["speaker_id"],
                display_name=canonical["display_name"],
                embedding=combined["embedding"],
                duration_seconds=combined["duration_seconds"],
                model_profile=model_profile,
                scene_id=args.scene,
                asset_id=scene.get("source_asset") or args.scene,
                group_id=combined["group_id"],
            )
        except SpeakerRegistryError as exc:
            raise SystemExit(str(exc)) from exc
        print(
            f"enrolled {combined['group_id']} as {canonical['speaker_id']} "
            f"({canonical['display_name']}), {combined['duration_seconds']:.1f}s"
        )

    try:
        save_speaker_registry(registry, args.speaker_registry)
    except SpeakerRegistryError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Saved Registry v2: {args.speaker_registry}")


def enroll(args):
    if args.config:
        _apply_enroll_project_profile(args, args.parser)
        enroll_v2(args)
    else:
        if not args.scene or not args.out:
            raise SystemExit("Legacy enrollment requires both --scene and --out, or use --config for Registry v2.")
        if args.speaker_registry:
            raise SystemExit("--speaker-registry requires --config so the embedding model profile can be verified.")
        enroll_legacy(args)


def _apply_project_profile(args, parser):
    """Resolve reusable scan defaults from an optional project.json profile."""
    args.project_id = None
    args.model_profile = None
    if args.config:
        try:
            profile = load_project_profile(args.config)
            model_profile = model_profile_from_project_config(profile.data)
        except (ProjectConfigError, SpeakerRegistryError) as exc:
            parser.error(str(exc))
        data = profile.data
        args.project_id = profile.project_id
        args.model_profile = model_profile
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
        args.asr_backend = asr_config["backend"]
        args.asr_model_id = asr_config.get("model_id")
        args.asr_revision = asr_config.get("revision")
        args.source_language = data["languages"]["source"]
        embedding_config = data["speaker_embedding"]
        args.embedding_backend = embedding_config["backend"]
        args.embedding_model_id = embedding_config["model_id"]
        args.embedding_revision = embedding_config.get("revision")

        selected_asr_backend = (
            "precomputed_words" if args.words else
            "whisperx_alignment" if args.alignment else
            "sherpa_parakeet" if args.asr_dir else
            asr_config["backend"]
        )
        if selected_asr_backend == "sherpa_parakeet" and args.sample_rate_hz != 16000:
            parser.error("The current Parakeet ASR adapter requires 16000 Hz input audio.")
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
                    "Supported: sherpa_parakeet, whisperx_alignment, precomputed_words."
                )

        segmentation = data["diarization"]["segmentation"]
        clustering = data["diarization"]["clustering"]
        registry_config = data["diarization"].get("registry") or {}
        args.pause = args.pause if args.pause is not None else segmentation.get("pause_seconds", PAUSE)
        args.min_turn_seconds = (
            args.min_turn_seconds if args.min_turn_seconds is not None
            else segmentation.get("min_turn_seconds", MIN_SECONDS)
        )
        args.split_on_punctuation = (
            args.split_on_punctuation if args.split_on_punctuation is not None
            else segmentation.get("split_on_punctuation", True)
        )
        args.short_turn_seconds = (
            args.short_turn_seconds if args.short_turn_seconds is not None
            else clustering.get("short_turn_seconds", SHORT_SECONDS)
        )
        args.threshold = (
            args.threshold if args.threshold is not None
            else clustering.get("distance_threshold", THRESHOLD)
        )
        args.min_group_seconds = (
            args.min_group_seconds if args.min_group_seconds is not None
            else registry_config.get("min_group_seconds", MIN_GROUP_SECONDS)
        )
        args.match_score = (
            args.match_score if args.match_score is not None
            else registry_config.get("match_score_threshold")
        )
        args.minimum_margin = (
            args.minimum_margin if args.minimum_margin is not None
            else registry_config.get("minimum_margin", 0.05)
        )
        registry_file = args.speaker_registry or registry_config.get("file") or "reference/speaker_registry.v2.json"
        args.speaker_registry = (
            args.speaker_registry if Path(registry_file).is_absolute()
            else str(profile.resolve_path(registry_file))
        )
        if args.corrections is None:
            correction_path = data.get("transcripts", {}).get("corrections_manifest")
            if correction_path:
                args.corrections = str(profile.resolve_path(correction_path))
        if args.speaker_catalog is None:
            catalog_path = registry_config.get("speaker_catalog")
            if catalog_path:
                args.speaker_catalog = str(profile.resolve_path(catalog_path))
        asr_chunking = asr_config.get("chunking", {})
        args.chunk_min_seconds = (
            args.chunk_min_seconds if args.chunk_min_seconds is not None
            else asr_chunking.get("min_seconds", 18.0)
        )
        args.chunk_max_seconds = (
            args.chunk_max_seconds if args.chunk_max_seconds is not None
            else asr_chunking.get("max_seconds", 28.0)
        )
        args.token_duration_seconds = (
            args.token_duration_seconds if args.token_duration_seconds is not None
            else asr_chunking.get("token_duration_seconds", 0.16)
        )
    else:
        if args.speaker_registry:
            parser.error("--speaker-registry requires --config to verify the model/preprocessing profile.")
        args.sample_rate_hz = 16000
        args.asr_backend = "sherpa_parakeet"
        args.asr_model_id = None
        args.asr_revision = None
        args.source_language = None
        args.embedding_backend = "sherpa_onnx"
        args.embedding_model_id = None
        args.embedding_revision = None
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
        args.minimum_margin = args.minimum_margin if args.minimum_margin is not None else 0.05

    missing = [name for name in ("wav", "scene", "model", "out") if getattr(args, name) is None]
    if missing:
        parser.error("Without --config, these scan arguments are required: " + ", ".join("--" + name for name in missing))
    if not any((args.asr_dir, args.alignment, args.words)):
        parser.error("Specify --asr-dir, --alignment, or --words (or configure ASR in project.json).")
    if args.asr_dir and not (0 < args.chunk_min_seconds < args.chunk_max_seconds):
        parser.error("--chunk-min-seconds must be positive and smaller than --chunk-max-seconds")
    if args.asr_dir and args.token_duration_seconds <= 0:
        parser.error("--token-duration-seconds must be positive")


def _apply_enroll_project_profile(args, parser):
    """Load project settings needed for a Registry v2 enrollment operation."""
    try:
        profile = load_project_profile(args.config)
        args.model_profile = model_profile_from_project_config(profile.data)
    except (ProjectConfigError, SpeakerRegistryError) as exc:
        parser.error(str(exc))
    data = profile.data
    registry_config = data["diarization"].get("registry") or {}
    args.project_id = profile.project_id
    args.scene = args.scene or profile.project_id
    args.out = args.out or str(profile.output_dir)
    registry_file = args.speaker_registry or registry_config.get("file") or "reference/speaker_registry.v2.json"
    args.speaker_registry = (
        args.speaker_registry if Path(registry_file).is_absolute()
        else str(profile.resolve_path(registry_file))
    )
    args.min_group_seconds = (
        args.min_group_seconds if args.min_group_seconds is not None
        else registry_config.get("min_group_seconds", MIN_GROUP_SECONDS)
    )
    if args.speaker_catalog is None and registry_config.get("speaker_catalog"):
        args.speaker_catalog = str(profile.resolve_path(registry_config["speaker_catalog"]))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    scan_parser = sub.add_parser("scan")
    scan_parser.add_argument("--config", help="optional universal project.json profile")
    scan_parser.add_argument("--wav", help="source audio file (overrides project profile)")
    scan_parser.add_argument("--scene", help="scene identifier (defaults to project_id)")
    scan_parser.add_argument("--model", help="speaker embedding model path")
    scan_parser.add_argument("--out", help="output directory")
    word_source = scan_parser.add_mutually_exclusive_group(required=False)
    word_source.add_argument("--asr-dir", help="Parakeet model folder")
    word_source.add_argument("--alignment", help="WhisperX alignment JSON")
    word_source.add_argument("--words", help="precomputed word timestamps JSON")
    scan_parser.add_argument("--corrections", help="optional version-1 JSON correction manifest keyed by line_id")
    scan_parser.add_argument("--speaker-catalog", help="optional canonical speaker-ID catalog JSON")
    scan_parser.add_argument("--speaker-registry", help="optional model-aware Registry v2 JSON (requires --config)")
    channel_policy = scan_parser.add_mutually_exclusive_group(required=False)
    channel_policy.add_argument("--channel", type=int, help="zero-based channel to select from a multi-channel source")
    channel_policy.add_argument("--downmix", choices=["mean"], help="explicitly average all source channels")
    scan_parser.add_argument("--audio-stream-index", type=int, help="absolute ffprobe stream index for media with multiple audio tracks")
    scan_parser.add_argument("--time-offset-seconds", type=float, default=None,
                              help="additional offset from extracted audio timeline to original media timeline")
    scan_parser.add_argument("--pause", type=float, default=None)
    scan_parser.add_argument("--min-turn-seconds", type=float, default=None)
    punctuation = scan_parser.add_mutually_exclusive_group(required=False)
    punctuation.add_argument("--split-on-punctuation", dest="split_on_punctuation", action="store_true")
    punctuation.add_argument("--no-punctuation", dest="split_on_punctuation", action="store_false")
    scan_parser.set_defaults(split_on_punctuation=None)
    scan_parser.add_argument("--short-turn-seconds", type=float, default=None)
    scan_parser.add_argument("--threshold", type=float, default=None, help="cosine-distance clustering threshold")
    scan_parser.add_argument("--min-group-seconds", type=float, default=None)
    scan_parser.add_argument("--match-score", type=float, default=None,
                             help="calibrated cosine-similarity threshold for Registry v2 identity assignment")
    scan_parser.add_argument("--minimum-margin", type=float, default=None,
                             help="minimum top-vs-runner-up score margin for Registry v2 identity assignment")
    scan_parser.add_argument("--chunk-min-seconds", type=float, default=None)
    scan_parser.add_argument("--chunk-max-seconds", type=float, default=None)
    scan_parser.add_argument("--token-duration-seconds", type=float, default=None)
    scan_parser.add_argument("--threads", type=int, default=4)

    enroll_parser = sub.add_parser("enroll")
    enroll_parser.add_argument("--config", help="project.json; required for model-aware Registry v2 enrollment")
    enroll_parser.add_argument("--scene", help="scene identifier (defaults to project_id in project.json)")
    enroll_parser.add_argument("--out", help="output directory (defaults to project output_dir)")
    enroll_parser.add_argument("--speaker-registry", help="override Registry v2 JSON path")
    enroll_parser.add_argument(
        "--name",
        action="append",
        required=True,
        metavar="GROUP[+GROUP...]=DISPLAY_NAME",
        help="human-reviewed group mapping; combine over-split groups with '+', e.g. speaker_3+speaker_8=Donovan",
    )
    enroll_parser.add_argument("--speaker-catalog", help="project speaker catalog with canonical IDs")
    enroll_parser.add_argument("--min-group-seconds", type=float, default=None)

    args = ap.parse_args()
    if args.cmd == "scan":
        _apply_project_profile(args, ap)
        scan(args)
    else:
        args.parser = ap
        if args.config:
            _apply_enroll_project_profile(args, ap)
            enroll_v2(args)
        else:
            if not args.scene or not args.out:
                ap.error("Legacy enrollment requires --scene and --out; Registry v2 enrollment uses --config.")
            args.min_group_seconds = args.min_group_seconds if args.min_group_seconds is not None else MIN_GROUP_SECONDS
            if args.speaker_registry:
                ap.error("--speaker-registry requires --config.")
            enroll_legacy(args)


if __name__ == "__main__":
    main()
