import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts.supravoice_export_speaker_review import (
    export_speaker_review,
    select_review_samples,
)
from supravoice.project import load_project_profile


def project_config():
    return {
        "schema_version": 1,
        "project_id": "review_demo",
        "languages": {"source": "en", "target": "ru"},
        "media": {"source_file": "media/source.wav", "time_offset_seconds": 2.0},
        "audio": {
            "sample_rate_hz": 16000,
            "channel_policy": {"mode": "select", "channel_index": 0},
        },
        "asr": {"backend": "precomputed_words", "words_path": "work/words.json"},
        "speaker_embedding": {
            "backend": "sherpa_onnx",
            "model_path": "models/embedding.onnx",
            "model_id": "test-speaker-model",
            "dimension": 3,
            "sample_rate_hz": 16000,
            "normalization": "l2",
            "preprocessing_profile_id": "mono_16k_channel0_v1",
        },
        "diarization": {
            "segmentation": {"pause_seconds": 0.3, "min_turn_seconds": 0.3, "split_on_punctuation": True},
            "clustering": {"distance_threshold": 0.75, "short_turn_seconds": 0.8},
        },
        "paths": {"work_dir": "work", "output_dir": "output"},
    }


class SpeakerReviewTests(unittest.TestCase):
    def test_selects_longest_spaced_samples_per_group(self):
        rows = [
            {"line_id": "L1", "group": "speaker_1", "start": 0.0, "end": 1.0, "text": "short"},
            {"line_id": "L2", "group": "speaker_1", "start": 1.2, "end": 4.0, "text": "long"},
            {"line_id": "L3", "group": "speaker_1", "start": 8.0, "end": 10.5, "text": "long distant"},
            {"line_id": "L4", "group": "speaker_2", "start": 4.0, "end": 5.5, "text": "other"},
        ]
        plans = select_review_samples(
            rows,
            samples_per_group=2,
            minimum_spacing_seconds=1.0,
        )
        first = next(item for item in plans if item["group"] == "speaker_1")
        self.assertEqual([row["line_id"] for row in first["samples"]], ["L2", "L3"])
        self.assertEqual(first["turn_count"], 3)
        self.assertAlmostEqual(first["total_speech_seconds"], 6.3)

    def test_exports_clips_using_source_timeline_offset_and_review_sheets(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            media_dir = root / "media"
            media_dir.mkdir()
            source = media_dir / "source.wav"
            waveform = np.linspace(-0.5, 0.5, 8 * 16000, dtype=np.float32)
            sf.write(source, waveform, 16000)

            config_path = root / "project.json"
            config_path.write_text(json.dumps(project_config()), encoding="utf-8")
            profile = load_project_profile(config_path)

            input_csv = root / "dialogue.csv"
            with input_csv.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "line_id", "start", "end", "group", "low_confidence", "text", "character"
                ])
                writer.writeheader()
                writer.writerow({
                    "line_id": "scene_L001", "start": "2.5", "end": "3.5",
                    "group": "speaker_1", "low_confidence": "0", "text": "Hello there.",
                    "character": "",
                })
                writer.writerow({
                    "line_id": "scene_L002", "start": "5.0", "end": "6.0",
                    "group": "speaker_1", "low_confidence": "1", "text": "Yes.",
                    "character": "",
                })

            output_dir = root / "work" / "speaker_review"
            report = export_speaker_review(
                profile,
                input_csv,
                output_dir,
                samples_per_group=2,
                minimum_spacing_seconds=0.5,
                padding_before_seconds=0.1,
                padding_after_seconds=0.1,
                review_sample_rate_hz=16000,
            )

            self.assertEqual(report["group_count"], 1)
            self.assertEqual(report["clip_count"], 2)
            self.assertTrue((output_dir / "review.csv").is_file())
            self.assertTrue((output_dir / "samples.csv").is_file())
            with (output_dir / "review.csv").open(encoding="utf-8-sig", newline="") as handle:
                review_rows = list(csv.DictReader(handle))
            self.assertEqual(review_rows[0]["group"], "speaker_1")
            self.assertEqual(review_rows[0]["review_status"], "pending")
            with (output_dir / "samples.csv").open(encoding="utf-8-sig", newline="") as handle:
                sample_rows = list(csv.DictReader(handle))
            self.assertEqual(len(sample_rows), 2)

            first_clip = output_dir / sample_rows[0]["clip_file"]
            info = sf.info(first_clip)
            self.assertEqual(info.samplerate, 16000)
            self.assertAlmostEqual(info.duration, 1.2, places=2)
            self.assertIn("scene_L001", sample_rows[0]["line_id"])


if __name__ == "__main__":
    unittest.main()
