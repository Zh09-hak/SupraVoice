import csv
import tempfile
import unittest
from pathlib import Path

from scripts.supravoice_force_align import (
    load_utterances,
    _mark_overlaps,
    _collect_word_overlaps,
)


class ForceAlignManifestTests(unittest.TestCase):
    def test_reads_existing_dub_script_csv_shape(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "scene_dub_script.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["line_id", "start", "end", "group", "character", "low_confidence", "text"],
                )
                writer.writeheader()
                writer.writerow({
                    "line_id": "scene_L001",
                    "start": "1.2",
                    "end": "2.4",
                    "group": "speaker_1",
                    "character": "Lincoln",
                    "low_confidence": "0",
                    "text": "Test line.",
                })
            rows = load_utterances(path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["line_id"], "scene_L001")
        self.assertEqual(rows[0]["text"], "Test line.")
        self.assertAlmostEqual(rows[0]["start"], 1.2)

    def test_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "rows.json"
            path.write_text(
                '[{"line_id":"a","start":0,"end":1,"text":"one"},'
                '{"line_id":"a","start":1,"end":2,"text":"two"}]',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Duplicate line ID"):
                load_utterances(path)

    def test_rejects_invalid_time_window(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "rows.json"
            path.write_text(
                '[{"line_id":"a","start":1,"end":1,"text":"one"}]',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "0 <= start < end"):
                load_utterances(path)

    def test_limit_selects_first_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "rows.json"
            path.write_text(
                '[{"line_id":"a","start":0,"end":1,"text":"one"},'
                '{"line_id":"b","start":1,"end":2,"text":"two"}]',
                encoding="utf-8",
            )
            rows = load_utterances(path, limit=1)
        self.assertEqual([row["line_id"] for row in rows], ["a"])

    def test_source_timestamps_are_mapped_to_zero_based_audio_timeline(self):
        from scripts.supravoice_force_align import _source_to_audio_time
        self.assertAlmostEqual(_source_to_audio_time(12.5, 10.0), 2.5)
        self.assertAlmostEqual(_source_to_audio_time(2.5, -1.0), 3.5)

    def test_rejects_non_finite_timeline_offset(self):
        from scripts.supravoice_force_align import _source_to_audio_time
        with self.assertRaisesRegex(ValueError, "finite"):
            _source_to_audio_time(2.0, float("inf"))

    def test_marks_all_overlapping_windows(self):
        rows = [
            {"start": 0.0, "end": 2.0},
            {"start": 0.5, "end": 0.8},
            {"start": 2.0, "end": 3.0},
        ]
        _mark_overlaps(rows)
        self.assertTrue(rows[0]["overlap_detected"])
        self.assertTrue(rows[1]["overlap_detected"])
        self.assertFalse(rows[2]["overlap_detected"])


    def test_reports_cross_utterance_word_overlaps_without_changing_timestamps(self):
        records = [
            {
                "line_id": "scene_L002",
                "words": [{"word": "us.", "start": 22.069, "end": 22.230, "alignment_score": 0.54}],
            },
            {
                "line_id": "scene_L003",
                "words": [{"word": "My", "start": 22.191, "end": 22.333, "alignment_score": 0.63}],
            },
        ]
        regions = _collect_word_overlaps(records)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0]["first"]["word"], "us.")
        self.assertEqual(regions[0]["second"]["word"], "My")
        self.assertAlmostEqual(regions[0]["start"], 22.191)
        self.assertAlmostEqual(regions[0]["end"], 22.230)
        self.assertAlmostEqual(regions[0]["duration_seconds"], 0.039)
        self.assertEqual(regions[0]["review_status"], "unreviewed_candidate")
        self.assertTrue(records[0]["word_overlap_detected"])
        self.assertTrue(records[1]["word_overlap_detected"])
        self.assertAlmostEqual(records[0]["words"][0]["start"], 22.069)
        self.assertAlmostEqual(records[1]["words"][0]["end"], 22.333)

    def test_ignores_word_intersections_inside_the_same_utterance(self):
        records = [{
            "line_id": "scene_L001",
            "words": [
                {"word": "one", "start": 1.0, "end": 1.4},
                {"word": "two", "start": 1.3, "end": 1.6},
            ],
        }]
        self.assertEqual(_collect_word_overlaps(records), [])
        self.assertFalse(records[0]["word_overlap_detected"])


if __name__ == "__main__":
    unittest.main()
