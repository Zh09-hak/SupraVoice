import unittest

from supravoice.adapters.contracts import AdapterError, ModelIdentity, normalize_word_records


class AdapterContractTests(unittest.TestCase):
    def test_normalizes_text_and_word_shapes_and_sorts_by_time(self):
        words = normalize_word_records([
            {"text": "world", "start_seconds": 1.0, "end_seconds": 1.4, "confidence": 0.9},
            {"word": "Hello", "start": 0.1, "end": 0.5, "token_id": 7},
        ])
        self.assertEqual([word.text for word in words], ["Hello", "world"])
        self.assertEqual(words[0].to_mapping()["token_id"], 7)
        self.assertEqual(words[1].confidence, 0.9)

    def test_rejects_missing_timestamps(self):
        with self.assertRaisesRegex(AdapterError, "needs text/word"):
            normalize_word_records([{"word": "hello", "start": 0.0}])

    def test_rejects_invalid_intervals(self):
        with self.assertRaisesRegex(AdapterError, "start < end"):
            normalize_word_records([{"word": "hello", "start": 2.0, "end": 1.0}])

    def test_rejects_out_of_range_confidence(self):
        with self.assertRaisesRegex(AdapterError, "confidence"):
            normalize_word_records([{"word": "hello", "start": 0.0, "end": 0.5, "confidence": 1.5}])

    def test_model_identity_requires_nonempty_names(self):
        with self.assertRaises(ValueError):
            ModelIdentity("", "model")


if __name__ == "__main__":
    unittest.main()
