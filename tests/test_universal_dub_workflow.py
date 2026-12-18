import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from scripts.supravoice_dub_script import enroll_v2, scan
from supravoice.registry import load_speaker_registry


def model_profile():
    return {
        "backend": "synthetic",
        "model_id": "synthetic-embedding-model",
        "revision": "test-v1",
        "embedding_dimension": 3,
        "sample_rate_hz": 16000,
        "normalization": "l2",
        "preprocessing_profile_id": "synthetic-mono-v1",
    }


class UniversalDubWorkflowTests(unittest.TestCase):
    def test_scan_correct_enroll_and_match_without_game_media_or_models(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "output"
            output.mkdir()
            words_path = root / "words.json"
            words_path.write_text(json.dumps([
                {"word": "Hello.", "start": 1.0, "end": 2.0},
                {"word": "Later.", "start": 4.0, "end": 5.0},
            ]), encoding="utf-8")

            correction_path = root / "corrections.json"
            correction_path.write_text(json.dumps({
                "schema_version": 1,
                "scene_id": "demo_scene",
                "language": "en",
                "corrections": [{
                    "line_id": "demo_scene_L001",
                    "expected_text": "Hello.",
                    "corrected_text": "Hi there.",
                    "status": "approved",
                }],
            }), encoding="utf-8")

            catalog_path = root / "speakers.json"
            catalog_path.write_text(json.dumps({
                "schema_version": 1,
                "speakers": [{
                    "speaker_id": "speaker_0001",
                    "display_name": "Alice",
                    "aliases": ["Alice"],
                }],
            }), encoding="utf-8")

            registry_path = root / "speaker_registry.v2.json"
            vectors = [
                np.asarray([1.0, 0.0, 0.0]),
                np.asarray([0.0, 1.0, 0.0]),
            ]
            args = SimpleNamespace(
                scene="demo_scene",
                out=str(output),
                wav=str(root / "synthetic_source.mkv"),
                sample_rate_hz=16000,
                channel=None,
                downmix=None,
                audio_stream_index=None,
                time_offset_seconds=0.25,
                words=str(words_path),
                alignment=None,
                asr_dir=None,
                pause=0.3,
                split_on_punctuation=True,
                min_turn_seconds=0.5,
                model=str(root / "synthetic_embedding.onnx"),
                threads=1,
                threshold=0.75,
                short_turn_seconds=0.8,
                min_group_seconds=0.5,
                model_profile=model_profile(),
                embedding_backend="sherpa_onnx",
                embedding_model_id="synthetic-embedding-model",
                embedding_revision="test-v1",
                asr_backend="precomputed_words",
                asr_model_id=None,
                asr_revision=None,
                source_language="en",
                speaker_registry=str(registry_path),
                match_score=None,
                minimum_margin=0.05,
                project_id="synthetic_project",
                config=str(root / "project.json"),
                chunk_min_seconds=18.0,
                chunk_max_seconds=28.0,
                token_duration_seconds=0.16,
                corrections=str(correction_path),
                speaker_catalog=str(catalog_path),
            )

            audio = np.zeros(8 * 16000, dtype=np.float32)
            metadata = {
                "source_path": args.wav,
                "timeline_offset_seconds": 0.25,
                "source_sample_rate": 16000,
                "source_channels": 1,
            }

            def fake_embedding_adapter():
                return SimpleNamespace(
                    model=SimpleNamespace(
                        backend="sherpa_onnx",
                        model_id="synthetic-embedding-model",
                        revision="test-v1",
                    ),
                    embed=Mock(side_effect=list(vectors)),
                )

            with patch("scripts.supravoice_dub_script.load_source_mono_audio",
                       return_value=(audio, metadata)), \
                 patch("scripts.supravoice_dub_script.create_embedding_adapter",
                       side_effect=lambda *args, **kwargs: fake_embedding_adapter()):
                scan(args)

            first_output = output / "demo_scene_dub_script.csv"
            with first_output.open("r", encoding="utf-8-sig", newline="") as handle:
                first_rows = list(csv.DictReader(handle))

            self.assertEqual(len(first_rows), 2)
            self.assertEqual(first_rows[0]["text"], "Hi there.")
            self.assertEqual(first_rows[0]["source_text"], "Hello.")
            self.assertEqual(first_rows[0]["correction_status"], "corrected")
            self.assertEqual(first_rows[0]["start"], "1.25")
            self.assertEqual(first_rows[0]["timestamp_source"], "precomputed")
            self.assertEqual(first_rows[0]["timing_quality"], "source_provided")
            self.assertEqual(first_rows[0]["asr_backend"], "precomputed_words")
            self.assertEqual(first_rows[0]["source_language"], "en")
            self.assertEqual(first_rows[0]["speaker_identity_status"], "not_enrolled")
            self.assertEqual(first_rows[0]["speaker_id"], "")

            args.name = ["speaker_1=Alice"]
            enroll_v2(args)
            self.assertTrue(registry_path.is_file())
            enrolled = load_speaker_registry(registry_path)
            self.assertEqual(enrolled["speakers"]["speaker_0001"]["sample_count"], 1)
            provenance = enrolled["speakers"]["speaker_0001"]["enrollments"][0]
            self.assertEqual(provenance["source_group_id"], "speaker_1")
            self.assertEqual(provenance["scene_id"], "demo_scene")

            args.match_score = 0.8
            audio = np.zeros(8 * 16000, dtype=np.float32)
            metadata = {
                "source_path": args.wav,
                "timeline_offset_seconds": 0.25,
                "source_sample_rate": 16000,
                "source_channels": 1,
            }

            with patch("scripts.supravoice_dub_script.load_source_mono_audio",
                       return_value=(audio, metadata)), \
                 patch("scripts.supravoice_dub_script.create_embedding_adapter",
                       side_effect=lambda *args, **kwargs: fake_embedding_adapter()):
                scan(args)

            with first_output.open("r", encoding="utf-8-sig", newline="") as handle:
                matched_rows = list(csv.DictReader(handle))
            self.assertEqual(matched_rows[0]["speaker_identity_status"], "matched")
            self.assertEqual(matched_rows[0]["speaker_id"], "speaker_0001")
            self.assertEqual(matched_rows[0]["character"], "Alice")
            self.assertEqual(matched_rows[1]["speaker_identity_status"], "unknown")
            self.assertEqual(matched_rows[1]["speaker_id"], "")


    def test_enroll_v2_combines_reviewed_groups_and_prevents_reuse(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "output"
            output.mkdir()
            catalog = root / "speakers.json"
            catalog.write_text(json.dumps({
                "schema_version": 1,
                "speakers": [{
                    "speaker_id": "speaker_0001",
                    "display_name": "Alice",
                    "aliases": ["Alice"],
                }],
            }), encoding="utf-8")
            centroids = {
                "model_profile": model_profile(),
                "source_asset": "media/game_scene.wav",
                "groups": {
                    "speaker_1": {"centroid": [1.0, 0.0, 0.0], "seconds": 2.0},
                    "speaker_2": {"centroid": [0.9, 0.1, 0.0], "seconds": 2.0},
                },
            }
            (output / "demo_scene_centroids.json").write_text(
                json.dumps(centroids), encoding="utf-8"
            )
            registry_path = root / "speaker_registry.v2.json"
            args = SimpleNamespace(
                out=str(output),
                scene="demo_scene",
                model_profile=model_profile(),
                speaker_catalog=str(catalog),
                speaker_registry=str(registry_path),
                min_group_seconds=4.0,
                name=["speaker_1+speaker_2=Alice"],
            )

            enroll_v2(args)
            registry = load_speaker_registry(registry_path)
            record = registry["speakers"]["speaker_0001"]
            self.assertEqual(record["sample_count"], 1)
            enrollment = record["enrollments"][0]
            self.assertEqual(enrollment["source_group_id"], "speaker_1+speaker_2")
            self.assertEqual(enrollment["duration_seconds"], 4.0)

            args.min_group_seconds = 1.0
            args.name = ["speaker_2=Alice"]
            with self.assertRaisesRegex(SystemExit, "already enrolled"):
                enroll_v2(args)


if __name__ == "__main__":
    unittest.main()
