import unittest

from supravoice.evaluation.utterance_timing import (
    convert_word_annotations_to_utterances,
    evaluate_utterance_timing,
)


class UtteranceTimingEvaluationTests(unittest.TestCase):
    def test_compares_source_window_and_aligned_word_envelope(self):
        alignment = {
            "model": "test-model",
            "aligned_records": [
                {
                    "line_id": "L1",
                    "source_start": 0.95,
                    "source_end": 2.05,
                    "words": [
                        {"word": "Hello", "start": 1.02, "end": 1.20},
                        {"word": "there.", "start": 1.35, "end": 1.82},
                    ],
                }
            ],
        }
        references = [{
            "annotation_id": "U1",
            "line_id": "L1",
            "sample_origin": "representative_only",
            "reference_start_seconds": "1.0",
            "reference_end_seconds": "1.8",
            "reference_status": "verified",
        }]
        report = evaluate_utterance_timing(references, alignment)
        source = report["predictors"]["source_window"]["metrics"]["all"]
        envelope = report["predictors"]["aligned_word_envelope"]["metrics"]["all"]
        self.assertEqual(source["utterance_count"], 1)
        self.assertEqual(envelope["utterance_count"], 1)
        self.assertAlmostEqual(source["start_boundary"]["mae_ms"], 50.0)
        self.assertAlmostEqual(source["end_boundary"]["mae_ms"], 250.0)
        self.assertAlmostEqual(envelope["start_boundary"]["mae_ms"], 20.0)
        self.assertAlmostEqual(envelope["end_boundary"]["mae_ms"], 20.0)
        self.assertEqual(report["evaluation_status"], "complete_reference")

    def test_ambiguous_rows_are_counted_but_excluded(self):
        references = [
            {
                "annotation_id": "U1", "line_id": "L1",
                "reference_start_seconds": "1.0", "reference_end_seconds": "1.2",
                "reference_status": "verified",
            },
            {
                "annotation_id": "U2", "line_id": "L2",
                "reference_start_seconds": "2.0", "reference_end_seconds": "bad-value",
                "reference_status": "ambiguous",
            },
        ]
        alignment = {"aligned_records": [
            {"line_id": "L1", "source_start": 1.0, "source_end": 1.2,
             "words": [{"word": "hi", "start": 1.0, "end": 1.2}]}
        ]}
        report = evaluate_utterance_timing(references, alignment)
        self.assertEqual(report["summary"]["ambiguous_utterances"], 1)
        self.assertEqual(report["summary"]["verified_reference_utterances"], 1)
        self.assertEqual(report["evaluation_status"], "reference_has_exclusions")

    def test_missing_alignment_line_is_reported(self):
        references = [{
            "annotation_id": "U1", "line_id": "missing",
            "reference_start_seconds": "1.0", "reference_end_seconds": "1.2",
            "reference_status": "verified",
        }]
        report = evaluate_utterance_timing(references, {"aligned_records": []})
        self.assertEqual(report["predictors"]["source_window"]["summary"]["coverage_percent"], 0.0)
        self.assertEqual(
            report["predictors"]["aligned_word_envelope"]["unmatched_utterances"][0]["reason"],
            "prediction_missing",
        )

    def test_invalid_verified_interval_is_rejected(self):
        reference = [{
            "annotation_id": "U1", "line_id": "L1",
            "reference_start_seconds": "2.0", "reference_end_seconds": "1.0",
            "reference_status": "verified",
        }]
        with self.assertRaisesRegex(ValueError, "reference_start < reference_end"):
            evaluate_utterance_timing(reference, {"aligned_records": []})

    def test_duplicate_reference_line_is_rejected(self):
        row = {
            "annotation_id": "U1", "line_id": "L1",
            "reference_start_seconds": "1.0", "reference_end_seconds": "1.2",
            "reference_status": "pending",
        }
        with self.assertRaisesRegex(ValueError, "Duplicate reference line_id"):
            evaluate_utterance_timing([row, {**row, "annotation_id": "U2"}], {"aligned_records": []})

    def test_migration_deduplicates_words_and_keeps_bad_time_ambiguous(self):
        base = {
            "line_id": "L1", "reference_start_seconds": "1.000",
            "reference_end_seconds": "2.000", "reference_status": "pending",
            "reviewer": "verified", "sample_partition": "representative",
            "source_audio": "audio.wav", "transcript_text": "hello there",
            "line_start_seconds": "0.9", "line_end_seconds": "2.1",
        }
        rows = [
            {**base, "annotation_id": "W1", "word_index": "0"},
            {**base, "annotation_id": "W2", "word_index": "1", "sample_partition": "challenge"},
            {**base, "line_id": "L2", "annotation_id": "W3",
             "reference_end_seconds": "2-350"},
        ]
        converted = convert_word_annotations_to_utterances(rows)
        self.assertEqual(len(converted), 2)
        self.assertEqual(converted[0]["sample_origin"], "mixed")
        self.assertEqual(converted[0]["reference_status"], "verified")
        self.assertEqual(converted[1]["reference_status"], "ambiguous")
        self.assertEqual(converted[1]["reference_end_seconds"], "2-350")

    def test_migration_rejects_inconsistent_duplicate_intervals(self):
        base = {
            "line_id": "L1", "reference_start_seconds": "1.0",
            "reference_end_seconds": "2.0", "reference_status": "pending",
            "reviewer": "verified", "sample_partition": "representative",
            "source_audio": "audio.wav", "transcript_text": "hello there",
            "line_start_seconds": "0.9", "line_end_seconds": "2.1",
        }
        with self.assertRaisesRegex(ValueError, "inconsistent reference_end_seconds"):
            convert_word_annotations_to_utterances([
                {**base, "annotation_id": "W1"},
                {**base, "annotation_id": "W2", "reference_end_seconds": "2.1"},
            ])


if __name__ == "__main__":
    unittest.main()
