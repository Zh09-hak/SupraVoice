import tempfile
import unittest
from pathlib import Path

from supravoice.transcripts import TranscriptError, apply_corrections, apply_corrections_to_csv


class TranscriptCorrectionTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {
            "schema_version": 1,
            "scene_id": "demo_scene",
            "language": "en",
            "corrections": [{
                "line_id": "demo_L001",
                "expected_text": 'He said, "wait, now!"',
                "corrected_text": 'He said, "wait a minute!"',
                "status": "approved",
            }],
        }
        self.rows = [
            {"line_id": "demo_L001", "start": "0.1", "end": "1.8", "text": 'He said, "wait, now!"'},
            {"line_id": "demo_L002", "start": "2.0", "end": "3.0", "text": "Nothing to correct."},
        ]

    def test_applies_only_targeted_line_and_preserves_original(self):
        rows, report = apply_corrections(self.rows, self.manifest, scene_id="demo_scene")
        self.assertEqual(rows[0]["text"], 'He said, "wait a minute!"')
        self.assertEqual(rows[0]["source_text"], 'He said, "wait, now!"')
        self.assertEqual(rows[0]["corrected_text"], 'He said, "wait a minute!"')
        self.assertEqual(rows[0]["correction_status"], "corrected")
        self.assertEqual(rows[1]["text"], "Nothing to correct.")
        self.assertEqual(report["applied"], 1)
        self.assertEqual(report["issues"], [])

    def test_is_idempotent(self):
        first, _ = apply_corrections(self.rows, self.manifest)
        second, report = apply_corrections(first, self.manifest)
        self.assertEqual(second[0]["text"], 'He said, "wait a minute!"')
        self.assertEqual(second[0]["source_text"], 'He said, "wait, now!"')
        self.assertEqual(report["already_applied"], 1)
        self.assertEqual(report["applied"], 0)

    def test_source_mismatch_fails_closed(self):
        rows = [{**self.rows[0], "text": "A different sentence."}]
        with self.assertRaisesRegex(TranscriptError, "Source-text mismatch"):
            apply_corrections(rows, self.manifest)

    def test_missing_line_id_fails_closed(self):
        rows = [{"line_id": "other_L001", "text": "Some line."}]
        with self.assertRaisesRegex(TranscriptError, "Correction IDs not found"):
            apply_corrections(rows, self.manifest)

    def test_scene_id_mismatch_fails_closed(self):
        with self.assertRaisesRegex(TranscriptError, "not 'wrong_scene'"):
            apply_corrections(self.rows, self.manifest, scene_id="wrong_scene")

    def test_duplicate_dialogue_ids_fail_closed(self):
        rows = self.rows + [dict(self.rows[0])]
        with self.assertRaisesRegex(TranscriptError, "Duplicate dialogue line_id"):
            apply_corrections(rows, self.manifest)

    def test_duplicate_correction_ids_fail_closed(self):
        manifest = {**self.manifest, "corrections": self.manifest["corrections"] * 2}
        with self.assertRaisesRegex(TranscriptError, "Duplicate correction"):
            apply_corrections(self.rows, manifest)

    def test_pending_correction_is_not_applied(self):
        manifest = {
            **self.manifest,
            "corrections": [{**self.manifest["corrections"][0], "status": "pending"}],
        }
        rows, report = apply_corrections(self.rows, manifest)
        self.assertEqual(rows[0]["text"], 'He said, "wait, now!"')
        self.assertEqual(rows[0]["correction_status"], "pending_review")
        self.assertEqual(report["pending"], 1)

    def test_csv_round_trip_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "input.csv"
            manifest_path = root / "corrections.json"
            output = root / "output.csv"
            source.write_text(
                'line_id,start,end,text\n'
                'demo_L001,0.1,1.8,"He said, ""wait, now!"""\n'
                'demo_L002,2.0,3.0,Nothing to correct.\n',
                encoding="utf-8-sig",
            )
            import json
            manifest_path.write_text(json.dumps(self.manifest), encoding="utf-8")
            report = apply_corrections_to_csv(source, manifest_path, output, scene_id="demo_scene")
            content = output.read_text(encoding="utf-8-sig")
            self.assertIn('"He said, ""wait a minute!"""', content)
            self.assertEqual(report["applied"], 1)
            self.assertTrue(source.exists())


if __name__ == "__main__":
    unittest.main()
