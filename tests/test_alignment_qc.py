import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from scripts.supravoice_alignment_qc import run
from supravoice.alignment_qc import analyze_alignment_quality, render_markdown_report


class AlignmentQualityControlTests(unittest.TestCase):
    def test_detects_crop_edge_and_low_score_without_mutating_input(self):
        alignment = {
            "backend": "whisperx_alignment",
            "aligned_records": [{
                "line_id": "GT029",
                "status": "aligned",
                "alignment_window": {"start": 114.29, "end": 116.59},
                "words": [
                    {"word": "They", "start": 114.2899, "end": 114.45, "alignment_score": 0.124},
                    {"word": "all", "start": 114.47, "end": 114.53, "alignment_score": 0.088},
                ],
                "unaligned_words": [],
            }],
        }
        original = json.loads(json.dumps(alignment))
        report = analyze_alignment_quality(alignment)

        self.assertEqual(alignment, original)
        record = report["records"][0]
        codes = [item["code"] for item in record["warnings"]]
        self.assertIn("CROP_EDGE_START", codes)
        self.assertIn("LOW_SCORE_NEAR_CROP_START", codes)
        self.assertNotIn("LOW_SCORE_NEAR_CROP_END", codes)
        self.assertNotIn("CROP_EDGE_END", codes)
        self.assertEqual(report["summary"]["crop_edge_start_record_count"], 1)
        self.assertEqual(report["summary"]["low_score_word_count"], 2)
        self.assertAlmostEqual(record["crop_edge_margins_seconds"]["start"], 0.0, places=3)

    def test_manual_window_gt029_is_not_flagged_as_crop_edge(self):
        alignment = {
            "audio": {"source_file": "fmv_0200_channel03_full.wav"},
            "input": {"padding_seconds": 0.15},
            "aligned_records": [{
                "line_id": "GT029",
                "status": "aligned",
                "alignment_window": {"start": 115.30, "end": 116.35},
                "words": [
                    {"word": "They", "start": 115.421, "end": 115.583, "alignment_score": 0.963},
                    {"word": "all", "start": 115.663, "end": 115.785, "alignment_score": 0.988},
                    {"word": "the", "start": 115.805, "end": 115.865, "alignment_score": 0.032},
                    {"word": "same?", "start": 115.926, "end": 116.229, "alignment_score": 0.881},
                ],
                "unaligned_words": [],
            }],
        }
        report = analyze_alignment_quality(alignment)
        record = report["records"][0]
        codes = [item["code"] for item in record["warnings"]]

        self.assertNotIn("CROP_EDGE_START", codes)
        self.assertNotIn("CROP_EDGE_END", codes)
        self.assertNotIn("LOW_SCORE_NEAR_CROP_START", codes)
        self.assertNotIn("LOW_SCORE_NEAR_CROP_END", codes)
        self.assertEqual([item["word"] for item in record["low_score_words"]], ["the"])
        self.assertEqual(report["summary"]["records_with_warnings"], 1)
        self.assertAlmostEqual(record["crop_edge_margins_seconds"]["start"], 0.121, places=3)
        self.assertAlmostEqual(record["crop_edge_margins_seconds"]["end"], 0.121, places=3)

    def test_flags_low_boundary_score_at_141ms_even_without_standard_edge_warning(self):
        report = analyze_alignment_quality({
            "aligned_records": [{
                "line_id": "scene3_L029",
                "status": "aligned",
                "alignment_window": {"start": 95.93, "end": 96.813},
                "words": [
                    {"word": "Now", "start": 96.0709, "end": 96.1709, "alignment_score": 0.222},
                    {"word": "if", "start": 96.2319, "end": 96.2719, "alignment_score": 0.011},
                    {"word": "we're", "start": 96.2919, "end": 96.3919, "alignment_score": 0.085},
                ],
            }]
        })
        codes = [item["code"] for item in report["records"][0]["warnings"]]
        self.assertNotIn("CROP_EDGE_START", codes)
        self.assertIn("LOW_SCORE_NEAR_CROP_START", codes)
        warning = next(item for item in report["records"][0]["warnings"]
                       if item["code"] == "LOW_SCORE_NEAR_CROP_START")
        self.assertEqual(warning["word"], "Now")
        self.assertAlmostEqual(warning["margin_seconds"], 0.1409, places=3)

    def test_reports_missing_window_invalid_intervals_and_unaligned_tokens(self):
        report = analyze_alignment_quality({
            "aligned_records": [{
                "line_id": "bad",
                "status": "partial",
                "words": [{"word": "hello", "start": 1.0, "end": 1.0}],
                "unaligned_words": ["world"],
            }]
        })
        codes = [item["code"] for item in report["records"][0]["warnings"]]
        self.assertIn("INVALID_WORD_INTERVAL", codes)
        self.assertIn("UNALIGNED_WORDS", codes)
        self.assertNotIn("MISSING_ALIGNMENT_WINDOW", codes)
        self.assertEqual(report["summary"]["invalid_word_interval_count"], 1)
        self.assertEqual(report["summary"]["records_with_unaligned_words"], 1)

    def test_reports_missing_alignment_window_when_word_intervals_exist(self):
        report = analyze_alignment_quality({
            "aligned_records": [{
                "line_id": "no-window",
                "status": "aligned",
                "words": [{"word": "hello", "start": 1.0, "end": 1.2}],
            }]
        })
        self.assertIn(
            "MISSING_ALIGNMENT_WINDOW",
            [item["code"] for item in report["records"][0]["warnings"]],
        )

    def test_rejects_invalid_thresholds_and_alignment_shapes(self):
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            analyze_alignment_quality({"aligned_records": []}, low_score_threshold=1.2)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            analyze_alignment_quality({"aligned_records": []}, crop_edge_threshold_seconds=-0.1)
        with self.assertRaisesRegex(ValueError, "boundary_edge_context_seconds"):
            analyze_alignment_quality({"aligned_records": []}, boundary_edge_context_seconds=-0.1)
        with self.assertRaisesRegex(ValueError, "aligned_records"):
            analyze_alignment_quality({"segments": []})

    def test_markdown_report_contains_warning_details(self):
        report = analyze_alignment_quality({
            "model": "test-model",
            "aligned_records": [{
                "line_id": "L1",
                "status": "aligned",
                "alignment_window": {"start": 1.0, "end": 2.0},
                "words": [{"word": "hello", "start": 1.01, "end": 1.2, "alignment_score": 0.2}],
            }]
        })
        markdown = render_markdown_report(report)
        self.assertIn("Alignment Quality Control", markdown)
        self.assertIn("CROP_EDGE_START", markdown)
        self.assertIn("LOW_ALIGNMENT_SCORE", markdown)
        self.assertIn("L1", markdown)

    def test_cli_writes_json_and_markdown_reports(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "alignment.json"
            output = root / "qc" / "alignment_qc.json"
            source.write_text(json.dumps({
                "model": "test-model",
                "aligned_records": [{
                    "line_id": "L1",
                    "status": "aligned",
                    "alignment_window": {"start": 0.0, "end": 2.0},
                    "words": [{"word": "hello", "start": 0.02, "end": 1.0, "alignment_score": 0.9}],
                }],
            }), encoding="utf-8")
            run(Namespace(
                input=str(source),
                output=str(output),
                markdown_output=None,
                crop_edge_threshold_seconds=0.10,
                low_score_threshold=0.50,
                boundary_edge_context_seconds=0.15,
            ))
            markdown_output = output.with_suffix(".md")
            self.assertTrue(output.is_file())
            self.assertTrue(markdown_output.is_file())
            loaded = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(loaded["source"]["alignment_file"], "alignment.json")
            self.assertEqual(loaded["summary"]["records_total"], 1)


if __name__ == "__main__":
    unittest.main()
