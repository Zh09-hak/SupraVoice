import unittest

from supravoice.evaluation.word_timing import evaluate_word_timing, normalize_word_token


class WordTimingEvaluationTests(unittest.TestCase):
    def test_token_normalization(self):
        self.assertEqual(normalize_word_token("What?"), "what")
        self.assertEqual(normalize_word_token("DON’T,"), "don't")

    def test_metrics_and_overlapping_words(self):
        alignment = {"aligned_records": [
            {"line_id": "L1", "words": [{"word": "hello,", "start": 1.02, "end": 1.18, "alignment_score": 0.8}]},
            {"line_id": "L2", "words": [{"word": "Yes.", "start": 1.12, "end": 1.30, "alignment_score": 0.7}]},
        ]}
        refs = [
            {"annotation_id": "A1", "sample_partition": "representative", "line_id": "L1",
             "word_index": "0", "token": "Hello", "reference_start_seconds": "1.0",
             "reference_end_seconds": "1.2", "reference_status": "verified"},
            {"annotation_id": "A2", "sample_partition": "challenge", "line_id": "L2",
             "word_index": "0", "token": "Yes", "reference_start_seconds": "1.1",
             "reference_end_seconds": "1.31", "reference_status": "verified"},
        ]
        result = evaluate_word_timing(refs, alignment)
        self.assertEqual(result["summary"]["matched_words"], 2)
        self.assertEqual(result["summary"]["alignment_word_coverage_percent"], 100.0)
        self.assertAlmostEqual(result["metrics"]["all"]["start_boundary"]["mae_ms"], 20.0)
        self.assertAlmostEqual(result["metrics"]["all"]["end_boundary"]["mae_ms"], 15.0)
        self.assertEqual(result["metrics"]["by_partition"]["challenge"]["word_count"], 1)

    def test_non_verified_rows_are_counted_not_scored(self):
        refs = [
            {"annotation_id": "A1", "line_id": "L1", "word_index": "0", "token": "hi", "reference_status": "pending"},
            {"annotation_id": "A2", "line_id": "L1", "word_index": "1", "token": "there", "reference_status": "ambiguous"},
            {"annotation_id": "A3", "line_id": "L1", "word_index": "2", "token": "again", "reference_status": "not_present"},
        ]
        result = evaluate_word_timing(refs, {"aligned_records": []})
        self.assertEqual(result["evaluation_status"], "no_verified_rows")
        self.assertEqual(result["summary"]["pending_words"], 1)
        self.assertEqual(result["summary"]["ambiguous_words"], 1)
        self.assertEqual(result["summary"]["not_present_words"], 1)

    def test_missing_prediction_and_token_mismatch(self):
        alignment = {"aligned_records": [{"line_id": "L1", "words": [{"word": "wrong", "start": 1.0, "end": 1.2}]}]}
        refs = [
            {"annotation_id": "A1", "line_id": "L1", "word_index": "0", "token": "right",
             "reference_start_seconds": "1", "reference_end_seconds": "1.2", "reference_status": "verified"},
            {"annotation_id": "A2", "line_id": "L2", "word_index": "0", "token": "missing",
             "reference_start_seconds": "2", "reference_end_seconds": "2.2", "reference_status": "verified"},
        ]
        result = evaluate_word_timing(refs, alignment)
        self.assertEqual(result["summary"]["matched_words"], 0)
        self.assertEqual({item["reason"] for item in result["unmatched_words"]},
                         {"token_mismatch", "prediction_missing"})

    def test_invalid_reference_interval_is_rejected(self):
        row = {"annotation_id": "A1", "line_id": "L1", "word_index": "0", "token": "word",
               "reference_start_seconds": "2", "reference_end_seconds": "1", "reference_status": "verified"}
        with self.assertRaisesRegex(ValueError, "reference_start < reference_end"):
            evaluate_word_timing([row], {"aligned_records": []})


if __name__ == "__main__":
    unittest.main()
