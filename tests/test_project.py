import json
import tempfile
import unittest
from pathlib import Path

from supravoice.project import ProjectConfigError, load_project_profile, validate_project_config


def sample_config():
    return {
        "schema_version": 1,
        "project_id": "demo_game",
        "languages": {"source": "en", "target": "ru"},
        "media": {"source_file": "media/scene.wav"},
        "audio": {
            "sample_rate_hz": 16000,
            "channel_policy": {"mode": "select", "channel_index": 2},
        },
        "asr": {"backend": "sherpa_parakeet", "model_path": "models/asr"},
        "speaker_embedding": {
            "backend": "sherpa_onnx",
            "model_path": "models/embedding.onnx",
            "model_id": "test-model",
            "revision": "test-v1",
            "dimension": 192,
            "sample_rate_hz": 16000,
            "normalization": "l2",
            "preprocessing_profile_id": "mono_16k_channel2_v1",
        },
        "diarization": {
            "segmentation": {
                "pause_seconds": 0.3,
                "min_turn_seconds": 0.3,
                "split_on_punctuation": True,
            },
            "clustering": {
                "distance_threshold": 0.75,
                "short_turn_seconds": 0.8,
            },
        },
        "paths": {"output_dir": "output", "work_dir": "work"},
    }


class ProjectProfileTests(unittest.TestCase):
    def test_loads_profile_and_resolves_relative_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "project.json"
            config_path.write_text(json.dumps(sample_config()), encoding="utf-8")
            profile = load_project_profile(config_path)
            self.assertEqual(profile.project_id, "demo_game")
            self.assertEqual(profile.source_language, "en")
            self.assertEqual(profile.target_language, "ru")
            self.assertEqual(profile.source_media_path, root / "media" / "scene.wav")
            self.assertEqual(profile.embedding_model_path, root / "models" / "embedding.onnx")
            self.assertEqual(profile.audio_loader_kwargs["channel_index"], 2)
            self.assertEqual(profile.audio_loader_kwargs["time_offset_seconds"], 0.0)

    def test_downmix_policy_maps_to_explicit_loader_argument(self):
        config = sample_config()
        config["audio"]["channel_policy"] = {"mode": "downmix", "method": "mean"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "project.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            profile = load_project_profile(path)
        self.assertEqual(profile.audio_loader_kwargs["downmix"], "mean")
        self.assertNotIn("channel_index", profile.audio_loader_kwargs)

    def test_explicit_media_timeline_offset_is_preserved(self):
        config = sample_config()
        config["media"]["time_offset_seconds"] = 0.375
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "project.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            profile = load_project_profile(path)
        self.assertEqual(profile.audio_loader_kwargs["time_offset_seconds"], 0.375)

    def test_rejects_non_finite_media_timeline_offset(self):
        config = sample_config()
        config["media"]["time_offset_seconds"] = float("inf")
        with self.assertRaisesRegex(ProjectConfigError, "must be finite"):
            validate_project_config(config)

    def test_rejects_unknown_channel_policy(self):
        config = sample_config()
        config["audio"]["channel_policy"] = {"mode": "automatic_guess"}
        with self.assertRaisesRegex(ProjectConfigError, "mode"):
            validate_project_config(config)

    def test_registry_file_and_match_margin_are_project_settings(self):
        config = sample_config()
        config["diarization"]["registry"] = {
            "file": "reference/voices.json",
            "match_score_threshold": 0.62,
            "minimum_margin": 0.12,
            "min_group_seconds": 3.5,
            "speaker_catalog": "reference/speakers.json",
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "project.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            profile = load_project_profile(path)
        self.assertEqual(
            profile.data["diarization"]["registry"]["file"],
            "reference/voices.json",
        )

    def test_rejects_invalid_registry_margin(self):
        config = sample_config()
        config["diarization"]["registry"] = {"minimum_margin": 2.1}
        with self.assertRaisesRegex(ProjectConfigError, "minimum_margin"):
            validate_project_config(config)

    def test_rejects_invalid_embedding_model_settings(self):
        config = sample_config()
        config["speaker_embedding"]["model_path"] = ""
        with self.assertRaisesRegex(ProjectConfigError, "model_path"):
            validate_project_config(config)

    def test_rejects_sample_rate_mismatch(self):
        config = sample_config()
        config["speaker_embedding"]["sample_rate_hz"] = 8000
        with self.assertRaisesRegex(ProjectConfigError, "must match"):
            validate_project_config(config)

    def test_rejects_missing_model_identity_metadata(self):
        config = sample_config()
        del config["speaker_embedding"]["model_id"]
        with self.assertRaisesRegex(ProjectConfigError, "model_id"):
            validate_project_config(config)

    def test_rejects_nonexistent_schema_version(self):
        config = sample_config()
        config["schema_version"] = 2
        with self.assertRaisesRegex(ProjectConfigError, "schema_version"):
            validate_project_config(config)

    def test_example_model_paths_match_the_download_script(self):
        repository_root = Path(__file__).resolve().parents[1]
        template = json.loads(
            (repository_root / "examples" / "project.template.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            template["asr"]["model_path"],
            "models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
        )
        self.assertEqual(
            template["speaker_embedding"]["model_path"],
            "models/sherpa/3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx",
        )
        downloader = (repository_root / "scripts" / "download_onnx_models.ps1").read_text(encoding="utf-8")
        self.assertIn("models\\sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8", downloader)
        self.assertIn("models\\sherpa\\3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx", downloader)


if __name__ == "__main__":
    unittest.main()
