from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

# ---------------------------------------------------------------------------
# SupraVoice: VAD segmentation -> per-clip Whisper Server transcription
# Local processing only. Requires FFmpeg in PATH and whisper-server running.
# ---------------------------------------------------------------------------

BASE_DIR = Path(r"C:\SupraVoice_Benchmark")
INPUT_AUDIO = BASE_DIR / "samples" / "fmv_0200_channel03_full.wav"
VAD_EXE = BASE_DIR / "src" / "whisper.cpp" / "build" / "bin" / "Release" / "whisper-vad-speech-segments.exe"
VAD_MODEL = BASE_DIR / "models" / "vad" / "ggml-silero-v6.2.0.bin"
OUTPUT_DIR = BASE_DIR / "results" / "large_v3_server_batch"
CLIPS_DIR = OUTPUT_DIR / "clips"

WHISPER_URL = "http://127.0.0.1:8080/inference"
LANGUAGE = "en"
THREADS = "6"

# Slightly more sensitive than the previous 0.50 run, to check the final
# seconds of dialogue the user heard around 7:20.
VAD_THRESHOLD = "0.40"
VAD_MIN_SPEECH_MS = "80"
VAD_MIN_SILENCE_MS = "250"
VAD_MAX_SPEECH_SECONDS = "10"
VAD_PADDING_MS = "250"
VAD_OVERLAP_SECONDS = "0.10"

# Keep intermediate WAVs for troubleshooting. They are small compared with
# the original recording and let us inspect any suspicious transcript later.
KEEP_CLIPS = True


def run_process(command: list[str], description: str) -> str:
    print(f"\n[RUN] {description}")
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        tail = result.stdout[-8000:] if result.stdout else "<no output>"
        raise RuntimeError(
            f"{description} failed with exit code {result.returncode}.\n{tail}"
        )
    return result.stdout or ""


def detect_vad_intervals() -> tuple[list[dict], str]:
    command = [
        str(VAD_EXE),
        "-f", str(INPUT_AUDIO),
        "-vm", str(VAD_MODEL),
        "-t", THREADS,
        "-vt", VAD_THRESHOLD,
        "-vspd", VAD_MIN_SPEECH_MS,
        "-vsd", VAD_MIN_SILENCE_MS,
        "-vmsd", VAD_MAX_SPEECH_SECONDS,
        "-vp", VAD_PADDING_MS,
        "-vo", VAD_OVERLAP_SECONDS,
        "-np",
    ]
    log = run_process(command, "Silero VAD segmentation")
    (OUTPUT_DIR / "vad_detection.log").write_text(log, encoding="utf-8")

    # The standalone VAD tool reports final intervals in centiseconds
    # (1/100 s), as stated in its --help output.
    pattern = re.compile(
        r"^Speech segment\s+(\d+):\s*start\s*=\s*([0-9]+(?:\.[0-9]+)?),\s*"
        r"end\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*$",
        re.MULTILINE,
    )
    matches = pattern.findall(log)
    if not matches:
        raise RuntimeError(
            "Could not parse VAD intervals from the tool output. "
            f"Check {OUTPUT_DIR / 'vad_detection.log'} for the raw log.\n"
            + log[-5000:]
        )

    intervals = []
    for segment_id, start_cs, end_cs in matches:
        start = float(start_cs) / 100.0
        end = float(end_cs) / 100.0
        if end <= start:
            continue
        intervals.append({
            "vad_id": int(segment_id),
            "start": round(start, 3),
            "end": round(end, 3),
            "duration": round(end - start, 3),
        })

    if not intervals:
        raise RuntimeError("VAD returned no valid speech intervals.")

    return intervals, log


def make_multipart(fields: dict[str, str], file_path: Path) -> tuple[bytes, str]:
    boundary = "----SupraVoiceBoundary" + uuid.uuid4().hex
    body_parts: list[bytes] = []

    for name, value in fields.items():
        body_parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n'
                "\r\n"
                f"{value}\r\n"
            ).encode("utf-8")
        )

    file_bytes = file_path.read_bytes()
    body_parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{file_path.name}"\r\n'
            "Content-Type: audio/wav\r\n"
            "\r\n"
        ).encode("utf-8")
        + file_bytes
        + b"\r\n"
    )
    body_parts.append(f"--{boundary}--\r\n".encode("utf-8"))

    return b"".join(body_parts), f"multipart/form-data; boundary={boundary}"


def transcribe_clip(clip_path: Path) -> dict:
    fields = {
        "language": LANGUAGE,
        "response_format": "verbose_json",
        "temperature": "0.0",
        "temperature_inc": "0.2",
        "no_speech_thold": "0.6",
    }
    body, content_type = make_multipart(fields, clip_path)
    request = Request(
        WHISPER_URL,
        data=body,
        headers={"Content-Type": content_type},
        method="POST",
    )
    try:
        with urlopen(request, timeout=300) as response:
            payload = response.read().decode("utf-8", errors="replace")
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Whisper Server HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(
            f"Cannot connect to {WHISPER_URL}. Make sure whisper-server.exe "
            f"is running. Details: {exc}"
        ) from exc

    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Whisper Server returned invalid JSON: {payload[:2000]}") from exc

    if not isinstance(data, dict):
        raise RuntimeError("Whisper Server response is not a JSON object.")
    return data


def extract_audio_clip(interval: dict, clip_path: Path) -> None:
    start = interval["start"]
    duration = interval["duration"]
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        "-ss", f"{start:.3f}",
        "-i", str(INPUT_AUDIO),
        "-t", f"{duration:.3f}",
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(clip_path),
    ]
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0 or not clip_path.exists() or clip_path.stat().st_size == 0:
        raise RuntimeError(
            f"FFmpeg failed for VAD interval {interval['vad_id']}.\n"
            f"{result.stderr[-4000:]}"
        )


def convert_to_global_timestamps(
    response: dict, interval: dict, next_id: int
) -> list[dict]:
    global_segments = []
    offset = float(interval["start"])

    for local_segment in response.get("segments", []):
        segment = dict(local_segment)
        local_start = float(segment.get("start", 0.0))
        local_end = float(segment.get("end", local_start))

        segment["whisper_local_id"] = segment.get("id")
        segment["id"] = next_id + len(global_segments)
        segment["vad_interval_id"] = interval["vad_id"]
        segment["clip_offset"] = round(offset, 3)
        segment["local_start"] = round(local_start, 3)
        segment["local_end"] = round(local_end, 3)
        segment["start"] = round(offset + local_start, 3)
        segment["end"] = round(offset + local_end, 3)

        words = segment.get("words")
        if isinstance(words, list):
            adjusted_words = []
            for local_word in words:
                word = dict(local_word)
                word_start = float(word.get("start", 0.0))
                word_end = float(word.get("end", word_start))
                word["local_start"] = round(word_start, 3)
                word["local_end"] = round(word_end, 3)
                word["start"] = round(offset + word_start, 3)
                word["end"] = round(offset + word_end, 3)
                adjusted_words.append(word)
            segment["words"] = adjusted_words

        global_segments.append(segment)

    return global_segments


def save_json(path: Path, content: dict) -> None:
    path.write_text(
        json.dumps(content, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def srt_timestamp(seconds: float) -> str:
    total_ms = max(0, round(seconds * 1000))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, milliseconds = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{milliseconds:03}"


def write_exports(segments: list[dict]) -> None:
    text_lines = []
    srt_blocks = []

    for index, segment in enumerate(segments, start=1):
        text = str(segment.get("text", "")).strip()
        if not text:
            continue
        text_lines.append(
            f"[{segment['start']:.2f} - {segment['end']:.2f}] {text}"
        )
        srt_blocks.append(
            f"{len(srt_blocks) + 1}\n"
            f"{srt_timestamp(float(segment['start']))} --> "
            f"{srt_timestamp(float(segment['end']))}\n"
            f"{text}\n"
        )

    (OUTPUT_DIR / "transcript.txt").write_text(
        "\n".join(text_lines) + "\n", encoding="utf-8"
    )
    (OUTPUT_DIR / "transcript.srt").write_text(
        "\n".join(srt_blocks), encoding="utf-8"
    )


def main() -> int:
    for required in (INPUT_AUDIO, VAD_EXE, VAD_MODEL):
        if not required.exists():
            print(f"[ERROR] File not found: {required}", file=sys.stderr)
            return 2

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)

    print("SupraVoice batch transcription")
    print(f"Input: {INPUT_AUDIO}")
    print(f"Whisper endpoint: {WHISPER_URL}")
    print(f"VAD threshold: {VAD_THRESHOLD}")

    try:
        intervals, vad_log = detect_vad_intervals()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    last_end = max(item["end"] for item in intervals)
    print(f"\n[OK] VAD found {len(intervals)} intervals.")
    print(f"[INFO] Last detected speech ends at {last_end:.2f} s ({last_end / 60:.2f} min).")
    if last_end < 438.0:
        print(
            "[WARNING] The last detected interval is earlier than about 7:18. "
            "You reported audible dialogue until roughly 7:20, so inspect the "
            "original audio around 7:12-7:22 and consider lowering VAD_THRESHOLD "
            "to 0.30 if speech is being missed."
        )

    result = {
        "task": "transcribe",
        "source_audio": str(INPUT_AUDIO),
        "whisper_endpoint": WHISPER_URL,
        "model_label": "ggml-large-v3.bin (as configured in whisper-server)",
        "language": "english",
        "vad": {
            "model": str(VAD_MODEL),
            "threshold": float(VAD_THRESHOLD),
            "min_speech_duration_ms": int(VAD_MIN_SPEECH_MS),
            "min_silence_duration_ms": int(VAD_MIN_SILENCE_MS),
            "max_speech_duration_s": float(VAD_MAX_SPEECH_SECONDS),
            "speech_padding_ms": int(VAD_PADDING_MS),
            "samples_overlap_s": float(VAD_OVERLAP_SECONDS),
            "interval_count": len(intervals),
            "last_interval_end_s": round(last_end, 3),
        },
        "vad_intervals": intervals,
        "segments": [],
        "failed_intervals": [],
    }

    partial_path = OUTPUT_DIR / "transcription.partial.json"
    final_path = OUTPUT_DIR / "transcription.json"
    started = time.perf_counter()

    for position, interval in enumerate(intervals, start=1):
        clip_path = CLIPS_DIR / f"vad_{interval['vad_id']:03d}.wav"
        print(
            f"\n[{position}/{len(intervals)}] VAD #{interval['vad_id']:03d}: "
            f"{interval['start']:.2f}-{interval['end']:.2f} s"
        )

        try:
            extract_audio_clip(interval, clip_path)
            response = transcribe_clip(clip_path)
            converted = convert_to_global_timestamps(
                response, interval, len(result["segments"])
            )
            result["segments"].extend(converted)
            print(f"[TEXT] {str(response.get('text', '')).strip()}")
            print(f"[OK] {len(converted)} Whisper segment(s)")
        except Exception as exc:
            message = str(exc)
            result["failed_intervals"].append({
                **interval,
                "error": message,
            })
            print(f"[ERROR] {message}", file=sys.stderr)

        # Save after every interval so an interruption does not lose progress.
        save_json(partial_path, result)
        write_exports(result["segments"])

        if not KEEP_CLIPS and clip_path.exists():
            clip_path.unlink()

    elapsed = time.perf_counter() - started
    result["processing_time_seconds"] = round(elapsed, 3)
    result["recognized_text"] = "\n".join(
        str(segment.get("text", "")).strip()
        for segment in result["segments"]
        if str(segment.get("text", "")).strip()
    )

    save_json(final_path, result)
    save_json(partial_path, result)
    write_exports(result["segments"])

    print("\n========== COMPLETE ==========")
    print(f"VAD intervals: {len(intervals)}")
    print(f"Whisper segments: {len(result['segments'])}")
    print(f"Failed intervals: {len(result['failed_intervals'])}")
    print(f"Processing time: {elapsed:.2f} s")
    print(f"JSON: {final_path}")
    print(f"TXT:  {OUTPUT_DIR / 'transcript.txt'}")
    print(f"SRT:  {OUTPUT_DIR / 'transcript.srt'}")
    print(f"VAD log: {OUTPUT_DIR / 'vad_detection.log'}")

    return 0 if not result["failed_intervals"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
