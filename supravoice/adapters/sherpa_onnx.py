"""Sherpa-ONNX implementations of the shared ASR and embedding contracts.

The optional sherpa-onnx package is imported only when an adapter is created,
so the reusable core and its synthetic tests do not require the runtime.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..audio import TARGET_SAMPLE_RATE
from ..embeddings import extract_embedding
from .contracts import AdapterError, ModelIdentity, WordTranscript, normalize_word_records


def _validate_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    if isinstance(sample_rate, bool) or sample_rate <= 0:
        raise AdapterError("sample_rate must be a positive integer")
    waveform = np.asarray(audio, dtype=np.float32)
    if waveform.ndim != 1:
        raise AdapterError("audio must be a mono one-dimensional waveform")
    if waveform.size == 0:
        raise AdapterError("audio waveform is empty")
    if not np.isfinite(waveform).all():
        raise AdapterError("audio waveform contains NaN or infinite values")
    return waveform


def _audio_chunks(
    audio: np.ndarray,
    sample_rate: int,
    *,
    minimum_seconds: float,
    maximum_seconds: float,
):
    """Split long audio at the quietest 100 ms point within a configured window."""
    if not 0 < minimum_seconds < maximum_seconds:
        raise ValueError("chunk lengths must satisfy 0 < minimum_seconds < maximum_seconds")
    hop = max(1, sample_rate // 10)
    position = 0
    while len(audio) - position > maximum_seconds * sample_rate:
        lower = position + int(minimum_seconds * sample_rate)
        upper = min(len(audio), position + int(maximum_seconds * sample_rate))
        candidates = list(range(lower, upper, hop))
        if not candidates:
            break
        energies = [
            float(np.mean(audio[index:min(index + hop, len(audio))] ** 2))
            for index in candidates
        ]
        cut = candidates[int(np.argmin(energies))] + hop // 2
        cut = min(max(cut, lower), upper)
        if cut <= position:
            raise AdapterError("audio chunking failed to advance")
        yield position / sample_rate, audio[position:cut]
        position = cut
    if position < len(audio):
        yield position / sample_rate, audio[position:]


class SherpaParakeetASRAdapter:
    """Offline Parakeet transducer adapter with explicitly approximate token ends.

    Parakeet token timestamps are used as the token start. End times are
    estimated using token_duration_seconds; a later forced-alignment stage can
    replace these estimates. The timing quality is recorded in metadata.
    """

    def __init__(
        self,
        model_dir: str | Path,
        *,
        num_threads: int = 4,
        chunk_min_seconds: float = 18.0,
        chunk_max_seconds: float = 28.0,
        token_duration_seconds: float = 0.16,
        sample_rate: int = TARGET_SAMPLE_RATE,
        model_id: str | None = None,
        revision: str | None = None,
    ) -> None:
        if num_threads <= 0:
            raise ValueError("num_threads must be positive")
        if sample_rate != TARGET_SAMPLE_RATE:
            raise ValueError(f"Current Parakeet adapter requires {TARGET_SAMPLE_RATE} Hz audio")
        if not 0 < chunk_min_seconds < chunk_max_seconds:
            raise ValueError("chunk lengths must satisfy 0 < minimum < maximum")
        if not np.isfinite(token_duration_seconds) or token_duration_seconds <= 0:
            raise ValueError("token_duration_seconds must be finite and positive")

        self.model_dir = Path(model_dir).expanduser()
        self.num_threads = num_threads
        self.chunk_min_seconds = float(chunk_min_seconds)
        self.chunk_max_seconds = float(chunk_max_seconds)
        self.token_duration_seconds = float(token_duration_seconds)
        self.sample_rate = sample_rate
        self.model = ModelIdentity(
            backend="sherpa_parakeet",
            model_id=model_id or self.model_dir.name,
            revision=revision,
        )
        self._recognizer: Any | None = None

    def _load_recognizer(self):
        if self._recognizer is not None:
            return self._recognizer
        model_files = {
            name: self.model_dir / name
            for name in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt")
        }
        missing = [str(path) for path in model_files.values() if not path.is_file()]
        if missing:
            raise AdapterError("Parakeet model files are missing: " + ", ".join(missing))
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise AdapterError(
                "The Parakeet adapter requires the optional 'sherpa-onnx' package. "
                "Install SupraVoice with the [sherpa] extra."
            ) from exc

        try:
            self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=str(model_files["encoder.int8.onnx"]),
                decoder=str(model_files["decoder.int8.onnx"]),
                joiner=str(model_files["joiner.int8.onnx"]),
                tokens=str(model_files["tokens.txt"]),
                model_type="nemo_transducer",
                num_threads=self.num_threads,
            )
        except Exception as exc:
            raise AdapterError(f"Could not initialize Parakeet model {self.model_dir}: {exc}") from exc
        return self._recognizer

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int,
        *,
        language: str | None = None,
    ) -> WordTranscript:
        waveform = _validate_audio(audio, sample_rate)
        if sample_rate != self.sample_rate:
            raise AdapterError(
                f"Parakeet expected {self.sample_rate} Hz audio, received {sample_rate} Hz"
            )
        recognizer = self._load_recognizer()
        records: list[dict[str, Any]] = []

        try:
            chunks = _audio_chunks(
                waveform,
                sample_rate,
                minimum_seconds=self.chunk_min_seconds,
                maximum_seconds=self.chunk_max_seconds,
            )
            for offset, part in chunks:
                stream = recognizer.create_stream()
                stream.accept_waveform(sample_rate, part)
                recognizer.decode_stream(stream)
                tokens = stream.result.tokens
                timestamps = stream.result.timestamps
                if len(tokens) != len(timestamps):
                    raise AdapterError(
                        "Parakeet returned a different number of tokens and timestamps"
                    )
                new_word = True
                for token, timestamp in zip(tokens, timestamps):
                    piece = str(token).replace("\u2581", " ")
                    start = offset + float(timestamp)
                    end = start + self.token_duration_seconds
                    if new_word or piece.startswith(" "):
                        if not piece.strip():
                            new_word = True
                            continue
                        records.append({
                            "word": piece.strip(),
                            "start": start,
                            "end": end,
                        })
                        new_word = False
                    else:
                        if not records:
                            continue
                        records[-1]["word"] += piece
                        if piece.strip(".?!,"):
                            records[-1]["end"] = end
        except AdapterError:
            raise
        except Exception as exc:
            raise AdapterError(f"Parakeet transcription failed: {exc}") from exc

        words = normalize_word_records(records)
        return WordTranscript(
            words=words,
            model=self.model,
            source_kind="asr",
            timing_quality="approximate_token_end",
            metadata={
                "sample_rate_hz": sample_rate,
                "language_hint": language,
                "chunk_min_seconds": self.chunk_min_seconds,
                "chunk_max_seconds": self.chunk_max_seconds,
                "token_duration_seconds": self.token_duration_seconds,
            },
        )


class SherpaOnnxSpeakerEmbeddingAdapter:
    """L2-normalized speaker embedding adapter for a Sherpa-ONNX ONNX model."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        num_threads: int = 4,
        sample_rate: int = TARGET_SAMPLE_RATE,
        model_id: str | None = None,
        revision: str | None = None,
    ) -> None:
        if num_threads <= 0:
            raise ValueError("num_threads must be positive")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        self.model_path = Path(model_path).expanduser()
        if not self.model_path.is_file():
            raise AdapterError(f"Speaker embedding model file does not exist: {self.model_path}")
        self.sample_rate = sample_rate
        self.num_threads = num_threads
        self.model = ModelIdentity(
            backend="sherpa_onnx",
            model_id=model_id or self.model_path.stem,
            revision=revision,
        )
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise AdapterError(
                "The speaker embedding adapter requires the optional 'sherpa-onnx' package. "
                "Install SupraVoice with the [sherpa] extra."
            ) from exc
        try:
            self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
                sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                    model=str(self.model_path),
                    num_threads=self.num_threads,
                )
            )
        except Exception as exc:
            raise AdapterError(
                f"Could not initialize speaker embedding model {self.model_path}: {exc}"
            ) from exc

    def embed(
        self,
        audio: np.ndarray,
        start_seconds: float,
        end_seconds: float,
        *,
        sample_rate: int,
    ) -> np.ndarray:
        waveform = _validate_audio(audio, sample_rate)
        if sample_rate != self.sample_rate:
            raise AdapterError(
                f"Invalid sample rate: expected {self.sample_rate} Hz audio, received {sample_rate} Hz"
            )
        try:
            return extract_embedding(
                self._extractor,
                waveform,
                start_seconds,
                end_seconds,
                sample_rate=sample_rate,
            )
        except (TypeError, ValueError) as exc:
            raise AdapterError(f"Speaker embedding extraction failed: {exc}") from exc
