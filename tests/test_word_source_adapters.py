import json
import tempfile
import unittest
from pathlib import Path

from supravoice.adapters.contracts import AdapterError
from supravoice.adapters.word_sources import (
    PrecomputedWordTimestampsLoader,
    WhisperXAlignmentLoader,
)


class WordSourceAdapterTests(unittest.TestCase):
    def test_loads_precomputed_word_list_and_records_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "words.json"
            path.write_text(json.dumps({
                "words": [
                    {"word": "there", "start": 0.5, "end": 0.8},
                    {"text": "Hi", "start": 0.1, "end": 0.3},
                ]
            }), encoding="utf-8")
            result = PrecomputedWordTimestampsLoader().load(path)

        self.assertEqual([word.text for word in result.words], ["Hi", "there"])
        self.assertEqual(result.source_kind, "precomputed")
        self.assertEqual(result.timing_quality, "source_provided")
        self.assertTrue(result.metadata["source_path"].endswith("words.json"))

    def test_rejects_invalid_precomputed_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "words.json"
            path.write_text(json.dumps({"segments": []}), encoding="utf-8")
            with self.assertRaisesRegex(AdapterError, "JSON array"):
                PrecomputedWordTimestampsLoader().load(path)

    def test_whisperx_loader_filters_non_speech_and_preserves_word_timestamps(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "alignment.json"
            path.write_text(json.dumps({
                "model": "mock-aligner",
                "model_revision": "test-v2",
                "aligned_records": [
                    {
                        "source_text": "Hello there",
                        "words": [
                            {"word": "there", "start": 0.5, "end": 0.8},
                            {"word": "Hello", "start": 0.1, "end": 0.4},
                        ],
                    },
                    {
                        "source_text": "*gunshot*",
                        "type": "non_speech",
                        "words": [{"word": "gunshot", "start": 0.9, "end": 1.2}],
                    },
                ],
            }), encoding="utf-8")
            result = WhisperXAlignmentLoader().load(path)

        self.assertEqual([word.text for word in result.words], ["Hello", "there"])
        self.assertEqual(result.source_kind, "alignment")
        self.assertEqual(result.timing_quality, "forced_alignment")
        self.assertEqual(result.model.revision, "test-v2")

    def test_whisperx_loader_requires_aligned_records(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "alignment.json"
            path.write_text(json.dumps({"segments": []}), encoding="utf-8")
            with self.assertRaisesRegex(AdapterError, "aligned_records"):
                WhisperXAlignmentLoader().load(path)


if __name__ == "__main__":
    unittest.main()
