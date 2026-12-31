import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from supravoice.adapters.sherpa_onnx import (
    SherpaOnnxSpeakerEmbeddingAdapter,
    SherpaParakeetASRAdapter,
)


class _FakeStream:
    def __init__(self):
        self.result = types.SimpleNamespace(
            tokens=["▁Hello", "▁world."],
            timestamps=[0.1, 0.6],
        )

    def accept_waveform(self, sample_rate, audio):
        self.sample_rate = sample_rate
        self.audio = audio

    def input_finished(self):
        pass


class _FakeRecognizer:
    def create_stream(self):
        return _FakeStream()

    def decode_stream(self, stream):
        return None


class _FakeEmbeddingStream:
    def accept_waveform(self, sample_rate, audio):
        self.sample_rate = sample_rate
        self.audio = audio

    def input_finished(self):
        pass


class _FakeEmbeddingExtractor:
    def create_stream(self):
        return _FakeEmbeddingStream()

    def compute(self, stream):
        return np.asarray([3.0, 4.0], dtype=np.float32)


class SherpaAdapterTests(unittest.TestCase):
    def test_parakeet_adapter_returns_contract_word_records(self):
        with tempfile.TemporaryDirectory() as temporary:
            model_dir = Path(temporary)
            for filename in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"):
                (model_dir / filename).write_text("placeholder", encoding="utf-8")

            fake_module = types.SimpleNamespace(
                OfflineRecognizer=types.SimpleNamespace(
                    from_transducer=lambda **kwargs: _FakeRecognizer()
                )
            )
            adapter = SherpaParakeetASRAdapter(
                model_dir,
                chunk_min_seconds=1.0,
                chunk_max_seconds=2.0,
                token_duration_seconds=0.2,
            )
            with patch.dict(sys.modules, {"sherpa_onnx": fake_module}):
                result = adapter.transcribe(np.ones(16000, dtype=np.float32), 16000, language="en")

        self.assertEqual([word.text for word in result.words], ["Hello", "world."])
        self.assertEqual(result.source_kind, "asr")
        self.assertEqual(result.timing_quality, "approximate_token_end")
        self.assertEqual(result.metadata["language_hint"], "en")

    def test_speaker_embedding_adapter_returns_l2_vector(self):
        with tempfile.TemporaryDirectory() as temporary:
            model_path = Path(temporary) / "speaker.onnx"
            model_path.write_text("placeholder", encoding="utf-8")
            fake_module = types.SimpleNamespace(
                SpeakerEmbeddingExtractorConfig=lambda **kwargs: kwargs,
                SpeakerEmbeddingExtractor=lambda config: _FakeEmbeddingExtractor(),
            )
            with patch.dict(sys.modules, {"sherpa_onnx": fake_module}):
                adapter = SherpaOnnxSpeakerEmbeddingAdapter(model_path)
                result = adapter.embed(
                    np.ones(16000, dtype=np.float32),
                    0.0,
                    1.0,
                    sample_rate=16000,
                )

        self.assertTrue(np.allclose(result, [0.6, 0.8]))
        self.assertAlmostEqual(float(np.linalg.norm(result)), 1.0)

    def test_embedding_adapter_rejects_wrong_sample_rate(self):
        with tempfile.TemporaryDirectory() as temporary:
            model_path = Path(temporary) / "speaker.onnx"
            model_path.write_text("placeholder", encoding="utf-8")
            fake_module = types.SimpleNamespace(
                SpeakerEmbeddingExtractorConfig=lambda **kwargs: kwargs,
                SpeakerEmbeddingExtractor=lambda config: _FakeEmbeddingExtractor(),
            )
            with patch.dict(sys.modules, {"sherpa_onnx": fake_module}):
                adapter = SherpaOnnxSpeakerEmbeddingAdapter(model_path)
                with self.assertRaisesRegex(Exception, "expected 16000 Hz"):
                    adapter.embed(
                        np.ones(8000, dtype=np.float32),
                        0.0,
                        1.0,
                        sample_rate=8000,
                    )


if __name__ == "__main__":
    unittest.main()
