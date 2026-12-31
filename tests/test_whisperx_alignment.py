import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from supravoice.adapters import AdapterError, WhisperXForcedAlignmentAdapter, create_alignment_adapter


class WhisperXForcedAlignmentAdapterTests(unittest.TestCase):
    def setUp(self):
        self.audio = np.zeros(16_000, dtype=np.float32)
        self.calls = []

        def load_align_model(**kwargs):
            self.calls.append(("load", kwargs))
            return object(), {"language": kwargs["language_code"], "type": "huggingface"}

        def align(segments, model, metadata, audio, device, **kwargs):
            self.calls.append(("align", segments, sample_rate := len(audio), device, kwargs))
            return {
                "segments": [
                    {
                        "start": segments[0]["start"],
                        "end": segments[0]["end"],
                        "text": segments[0]["text"],
                        "words": [
                            {"word": "hello", "start": 0.1, "end": 0.35, "score": 0.91},
                            {"word": "world", "start": None, "end": None},
                        ],
                    }
                ],
                "word_segments": [],
            }

        fake_whisperx = SimpleNamespace(
            load_align_model=load_align_model,
            align=align,
        )
        fake_torch = SimpleNamespace(set_num_threads=lambda count: None)
        self.modules = {"whisperx": fake_whisperx, "torch": fake_torch}

    def test_align_returns_normalized_words_and_keeps_unaligned_tokens(self):
        adapter = WhisperXForcedAlignmentAdapter("en", device="cpu", num_threads=2)
        with patch.dict(sys.modules, self.modules):
            with patch("importlib.metadata.version", return_value="3.8.6"):
                result = adapter.align(self.audio, 16_000, "hello world")

        self.assertEqual(result.source_kind, "alignment")
        self.assertEqual(result.timing_quality, "forced_alignment")
        self.assertEqual(result.model.backend, "whisperx_alignment")
        self.assertEqual(len(result.words), 1)
        self.assertEqual(result.words[0].text, "hello")
        self.assertAlmostEqual(result.words[0].start, 0.1)
        self.assertEqual(result.words[0].attributes["alignment_score"], 0.91)
        self.assertEqual(result.metadata["unaligned_words"], ["world"])
        self.assertEqual(result.metadata["whisperx_version"], "3.8.6")
        self.assertEqual(len([call for call in self.calls if call[0] == "load"]), 1)

    def test_model_is_loaded_once_for_multiple_alignment_calls(self):
        adapter = WhisperXForcedAlignmentAdapter("en")
        with patch.dict(sys.modules, self.modules):
            with patch("importlib.metadata.version", return_value="3.8.6"):
                adapter.align(self.audio, 16_000, "hello")
                adapter.align(self.audio, 16_000, "hello again")
        self.assertEqual(len([call for call in self.calls if call[0] == "load"]), 1)

    def test_align_window_uses_requested_window(self):
        adapter = WhisperXForcedAlignmentAdapter("en")
        with patch.dict(sys.modules, self.modules):
            with patch("importlib.metadata.version", return_value="3.8.6"):
                adapter.align_window(
                    self.audio, 16_000, "hello",
                    start_seconds=0.2, end_seconds=0.8,
                )
        call = [call for call in self.calls if call[0] == "align"][0]
        self.assertEqual(call[1][0]["start"], 0.2)
        self.assertEqual(call[1][0]["end"], 0.8)

    def test_rejects_non_mono_audio(self):
        adapter = WhisperXForcedAlignmentAdapter("en")
        with self.assertRaisesRegex(AdapterError, "mono"):
            adapter.align(np.zeros((100, 2), dtype=np.float32), 16_000, "hello")

    def test_rejects_non_finite_audio(self):
        adapter = WhisperXForcedAlignmentAdapter("en")
        audio = self.audio.copy()
        audio[10] = np.nan
        with self.assertRaisesRegex(AdapterError, "NaN"):
            adapter.align(audio, 16_000, "hello")

    def test_requires_16khz(self):
        adapter = WhisperXForcedAlignmentAdapter("en")
        with self.assertRaisesRegex(AdapterError, "16000 Hz"):
            adapter.align(np.zeros(8_000, dtype=np.float32), 8_000, "hello")

    def test_rejects_empty_text_and_invalid_window(self):
        adapter = WhisperXForcedAlignmentAdapter("en")
        with self.assertRaisesRegex(AdapterError, "non-empty"):
            adapter.align(self.audio, 16_000, "   ")
        with self.assertRaisesRegex(AdapterError, "alignment window"):
            adapter.align_window(
                self.audio, 16_000, "hello",
                start_seconds=0.8, end_seconds=0.2,
            )

    def test_factory_creates_whisperx_adapter_lazily(self):
        adapter = create_alignment_adapter("whisperx", language="en", device="cpu")
        self.assertIsInstance(adapter, WhisperXForcedAlignmentAdapter)
        self.assertEqual(adapter.model.model_id, "whisperx_default_en")

    def test_model_cache_path_is_expanded(self):
        adapter = WhisperXForcedAlignmentAdapter("en", model_dir="~/whisperx-models")
        self.assertTrue(str(adapter.model_dir).startswith(str(Path.home())))


if __name__ == "__main__":
    unittest.main()
