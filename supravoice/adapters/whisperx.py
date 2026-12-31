"""Live WhisperX forced-alignment adapter.

WhisperX is an optional dependency. It is imported only when alignment begins,
so the Parakeet/ERes2Net runtime remains independent of PyTorch and WhisperX.
"""
from __future__ import annotations

import importlib
import importlib.metadata
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import AdapterError, ModelIdentity, WordTranscript, normalize_word_records


class WhisperXForcedAlignmentAdapter:
    """Align owner-supplied text to mono 16 kHz audio using WhisperX.

    This adapter does not transcribe or correct text. The caller must provide
    the text that should be aligned. Word scores are retained as alignment_score
    metadata; they are not treated as calibrated probabilities.
    """

    sample_rate = 16_000

    def __init__(
        self,
        language: str,
        *,
        device: str = "cpu",
        model_name: str | None = None,
        model_dir: str | Path | None = None,
        num_threads: int = 4,
        revision: str | None = None,
    ) -> None:
        if not isinstance(language, str) or not language.strip():
            raise ValueError("language must be a non-empty language code")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty device name")
        if num_threads <= 0:
            raise ValueError("num_threads must be positive")
        if model_name is not None and not str(model_name).strip():
            raise ValueError("model_name must be non-empty when supplied")

        self.language = language.strip().casefold()
        self.device = device.strip()
        self.model_name = str(model_name).strip() if model_name else None
        self.model_dir = Path(model_dir).expanduser() if model_dir else None
        self.num_threads = int(num_threads)
        self.revision = revision
        self.model = ModelIdentity(
            backend="whisperx_alignment",
            model_id=self.model_name or f"whisperx_default_{self.language}",
            revision=revision,
        )
        self._whisperx: Any | None = None
        self._align_model: Any | None = None
        self._align_metadata: dict[str, Any] | None = None
        self._whisperx_version: str | None = None

    @staticmethod
    def _validate_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
            raise AdapterError("sample_rate must be a positive integer")
        waveform = np.asarray(audio, dtype=np.float32)
        if waveform.ndim != 1:
            raise AdapterError("audio must be a mono one-dimensional waveform")
        if waveform.size == 0:
            raise AdapterError("audio waveform is empty")
        if not np.isfinite(waveform).all():
            raise AdapterError("audio waveform contains NaN or infinite values")
        if sample_rate != WhisperXForcedAlignmentAdapter.sample_rate:
            raise AdapterError(
                "WhisperX forced alignment requires 16000 Hz audio; "
                f"received {sample_rate} Hz. Resample through the shared audio loader first."
            )
        return waveform

    def _load_model(self) -> tuple[Any, dict[str, Any]]:
        if self._align_model is not None and self._align_metadata is not None:
            return self._align_model, self._align_metadata

        if sys.version_info >= (3, 14):
            raise AdapterError(
                "The current WhisperX release requires Python <3.14. "
                "Create a dedicated Python 3.13 (or 3.12) environment; "
                "do not replace the existing Sherpa-ONNX environment."
            )

        try:
            import whisperx
        except Exception as exc:
            raise AdapterError(
                "WhisperX is not available in this Python environment. "
                "Activate the dedicated alignment environment and install "
                "SupraVoice's optional alignment dependencies."
            ) from exc

        try:
            import torch
            if self.device == "cpu":
                torch.set_num_threads(self.num_threads)
            kwargs: dict[str, Any] = {}
            if self.model_name:
                kwargs["model_name"] = self.model_name
            if self.model_dir is not None:
                kwargs["model_dir"] = str(self.model_dir)
            align_model, align_metadata = whisperx.load_align_model(
                language_code=self.language,
                device=self.device,
                **kwargs,
            )
        except Exception as exc:
            raise AdapterError(
                f"Could not load WhisperX alignment model for language "
                f"{self.language!r} on device {self.device!r}: {exc}"
            ) from exc

        self._whisperx = whisperx
        self._align_model = align_model
        self._align_metadata = align_metadata
        try:
            self._whisperx_version = importlib.metadata.version("whisperx")
        except importlib.metadata.PackageNotFoundError:
            self._whisperx_version = "unknown"

        if self.model_name is None:
            try:
                alignment_module = importlib.import_module("whisperx.alignment")
                default_name = (
                    getattr(alignment_module, "DEFAULT_ALIGN_MODELS_TORCH", {}).get(self.language)
                    or getattr(alignment_module, "DEFAULT_ALIGN_MODELS_HF", {}).get(self.language)
                )
                if (
                    align_metadata.get("type") == "huggingface"
                    and default_name in getattr(alignment_module, "TORCHAUDIO_PIPELINE_TO_HF", {})
                ):
                    default_name = alignment_module.TORCHAUDIO_PIPELINE_TO_HF[default_name]
                if default_name:
                    self.model = ModelIdentity(
                        backend="whisperx_alignment",
                        model_id=default_name,
                        revision=self.revision,
                    )
            except Exception:
                # Preserve the explicit language-scoped fallback identity if the
                # WhisperX internals do not expose their default model map.
                pass
        return align_model, align_metadata

    def align(
        self,
        audio: np.ndarray,
        sample_rate: int,
        text: str,
        *,
        language: str | None = None,
    ) -> WordTranscript:
        """Align one transcript against the full supplied clip."""
        waveform = self._validate_audio(audio, sample_rate)
        return self.align_window(
            waveform,
            sample_rate,
            text,
            start_seconds=0.0,
            end_seconds=len(waveform) / float(sample_rate),
            language=language,
        )

    def align_window(
        self,
        audio: np.ndarray,
        sample_rate: int,
        text: str,
        *,
        start_seconds: float,
        end_seconds: float,
        language: str | None = None,
    ) -> WordTranscript:
        """Align text to a time window within an already loaded audio clip."""
        waveform = self._validate_audio(audio, sample_rate)
        if not isinstance(text, str) or not text.strip():
            raise AdapterError("text to align must be a non-empty string")
        if language is not None and language.strip().casefold() != self.language:
            raise AdapterError(
                f"Adapter language is {self.language!r}, but call requested {language!r}. "
                "Create a separate adapter for each language."
            )

        try:
            start = float(start_seconds)
            end = float(end_seconds)
        except (TypeError, ValueError) as exc:
            raise AdapterError("alignment window boundaries must be numeric") from exc
        duration = len(waveform) / float(sample_rate)
        if not all(math.isfinite(value) for value in (start, end)):
            raise AdapterError("alignment window boundaries must be finite")
        if start < 0 or end <= start or end > duration + 1e-3:
            raise AdapterError(
                f"alignment window must satisfy 0 <= start < end <= audio duration ({duration:.3f}s)"
            )
        end = min(end, duration)

        align_model, align_metadata = self._load_model()
        segment = {"start": start, "end": end, "text": text.strip()}
        try:
            result = self._whisperx.align(
                [segment],
                align_model,
                align_metadata,
                waveform,
                self.device,
                interpolate_method="ignore",
                return_char_alignments=False,
                print_progress=False,
            )
        except Exception as exc:
            raise AdapterError(f"WhisperX forced alignment failed: {exc}") from exc

        aligned_segments = result.get("segments", []) if isinstance(result, dict) else []
        if not isinstance(aligned_segments, list):
            raise AdapterError("WhisperX returned an invalid alignment result: 'segments' is not a list")

        records: list[dict[str, Any]] = []
        unaligned_words: list[str] = []
        for segment_result in aligned_segments:
            if not isinstance(segment_result, dict):
                continue
            items = segment_result.get("words", [])
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                token = str(item.get("word", item.get("text", ""))).strip()
                if not token:
                    continue
                word_start = item.get("start")
                word_end = item.get("end")
                if word_start is None or word_end is None:
                    unaligned_words.append(token)
                    continue
                record: dict[str, Any] = {
                    "word": token,
                    "start": word_start,
                    "end": word_end,
                }
                if item.get("score") is not None:
                    record["alignment_score"] = item["score"]
                records.append(record)

        words = normalize_word_records(records)
        return WordTranscript(
            words=words,
            model=self.model,
            source_kind="alignment",
            timing_quality="forced_alignment",
            metadata={
                "language": self.language,
                "device": self.device,
                "sample_rate_hz": sample_rate,
                "alignment_window": {"start": start, "end": end},
                "whisperx_version": self._whisperx_version,
                "align_model_type": align_metadata.get("type"),
                "unaligned_words": unaligned_words,
                "unaligned_word_count": len(unaligned_words),
                "aligned_word_count": len(words),
            },
        )
