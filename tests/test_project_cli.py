import argparse
import json
import tempfile
import unittest
from pathlib import Path

from scripts.supravoice_dub_script import _apply_project_profile as apply_dub_profile
from scripts.supravoice_word_turn_diarize import _apply_project_profile as apply_diarization_profile


def make_profile():
    return {
        "schema_version": 1,
        "project_id": "other_game",
        "languages": {"source": "ja", "target": "ru"},
        "media": {"source_file": "assets/cutscene.mkv", "audio_stream_index": 3, "time_offset_seconds": 0.375},
        "audio": {
            "sample_rate_hz": 16000,
            "channel_policy": {"mode": "select", "channel_index": 1},
        },
        "asr": {"backend": "precomputed_words", "words_path": "work/words.json"},
        "speaker_embedding": {
            "backend": "sherpa_onnx",
            "model_path": "models/embedding.onnx",
            "model_id": "test-model",
            "revision": "test-v1",
            "sample_rate_hz": 16000,
            "dimension": 192,
            "normalization": "l2",
            "preprocessing_profile_id": "mono_16k_channel1_v1",
        },
        "diarization": {
            "segmentation": {
                "pause_seconds": 0.45,
                "min_turn_seconds": 0.25,
                "split_on_punctuation": False,
            },
            "clustering": {
                "distance_threshold": 0.68,
                "short_turn_seconds": 0.9,
            },
            "registry": {
                "match_score_threshold": None,
                "min_group_seconds": 5.0,
                "speaker_catalog": "reference/speakers.json",
            },
        },
        "transcripts": {"corrections_manifest": "reference/corrections.json"},
        "paths": {"work_dir": "work", "output_dir": "build"},
    }


def dub_namespace(config_path):
    return argparse.Namespace(
        config=str(config_path), project_id=None, wav=None, scene=None, model=None, out=None,
        channel=None, downmix=None, audio_stream_index=None, time_offset_seconds=None, sample_rate_hz=None,
        asr_dir=None, alignment=None, words=None, pause=None, min_turn_seconds=None,
        split_on_punctuation=None, short_turn_seconds=None, threshold=None,
        min_group_seconds=None, match_score=None, minimum_margin=None, speaker_registry=None,
        corrections=None, speaker_catalog=None, chunk_min_seconds=None, chunk_max_seconds=None, token_duration_seconds=None,
    )


def diarization_namespace(config_path):
    return argparse.Namespace(
        config=str(config_path), project_id=None, wav=None, model=None, out=None,
        channel=None, downmix=None, audio_stream_index=None, time_offset_seconds=None, sample_rate_hz=None,
        asr_dir=None, alignment=None, words=None, pause=None, min_seconds=None,
        split_on_punctuation=None, short_seconds=None, thresholds=None,
        chunk_min_seconds=None, chunk_max_seconds=None, token_duration_seconds=None,
    )


class ProjectCliProfileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.profile_path = self.root / "project.json"
        self.profile_path.write_text(json.dumps(make_profile()), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_dub_cli_receives_profile_settings(self):
        args = dub_namespace(self.profile_path)
        apply_dub_profile(args, argparse.ArgumentParser())
        self.assertEqual(args.project_id, "other_game")
        self.assertEqual(args.scene, "other_game")
        self.assertEqual(args.wav, str(self.root / "assets" / "cutscene.mkv"))
        self.assertEqual(args.model, str(self.root / "models" / "embedding.onnx"))
        self.assertEqual(args.out, str(self.root / "build"))
        self.assertEqual(args.words, str(self.root / "work" / "words.json"))
        self.assertEqual(args.asr_backend, "precomputed_words")
        self.assertEqual(args.source_language, "ja")
        self.assertEqual(args.embedding_backend, "sherpa_onnx")
        self.assertEqual(args.embedding_model_id, "test-model")
        self.assertEqual(args.audio_stream_index, 3)
        self.assertEqual(args.time_offset_seconds, 0.375)
        self.assertEqual(args.channel, 1)
        self.assertEqual(args.pause, 0.45)
        self.assertFalse(args.split_on_punctuation)
        self.assertEqual(args.threshold, 0.68)
        self.assertIsNone(args.match_score)
        self.assertEqual(args.minimum_margin, 0.05)
        self.assertEqual(args.speaker_registry, str(self.root / "reference" / "speaker_registry.v2.json"))
        self.assertEqual(args.speaker_catalog, str(self.root / "reference" / "speakers.json"))
        self.assertEqual(args.corrections, str(self.root / "reference" / "corrections.json"))

    def test_dub_cli_explicit_arguments_override_profile(self):
        args = dub_namespace(self.profile_path)
        args.wav = "override.wav"
        args.scene = "different_scene"
        args.channel = 0
        args.threshold = 0.5
        args.match_score = 0.8
        args.minimum_margin = 0.12
        args.speaker_registry = "registry/voices.json"
        apply_dub_profile(args, argparse.ArgumentParser())
        self.assertEqual(args.wav, "override.wav")
        self.assertEqual(args.scene, "different_scene")
        self.assertEqual(args.channel, 0)
        self.assertEqual(args.threshold, 0.5)
        self.assertEqual(args.match_score, 0.8)
        self.assertEqual(args.minimum_margin, 0.12)
        self.assertEqual(args.speaker_registry, str(self.root / "registry" / "voices.json"))

    def test_word_turn_cli_receives_profile_settings(self):
        args = diarization_namespace(self.profile_path)
        apply_diarization_profile(args, argparse.ArgumentParser())
        self.assertEqual(args.project_id, "other_game")
        self.assertEqual(args.wav, str(self.root / "assets" / "cutscene.mkv"))
        self.assertEqual(args.model, str(self.root / "models" / "embedding.onnx"))
        self.assertEqual(args.out, str(self.root / "build" / "diarization"))
        self.assertEqual(args.words, str(self.root / "work" / "words.json"))
        self.assertEqual(args.asr_backend, "precomputed_words")
        self.assertEqual(args.source_language, "ja")
        self.assertEqual(args.embedding_backend, "sherpa_onnx")
        self.assertEqual(args.embedding_model_id, "test-model")
        self.assertEqual(args.audio_stream_index, 3)
        self.assertEqual(args.time_offset_seconds, 0.375)
        self.assertEqual(args.channel, 1)
        self.assertEqual(args.pause, 0.45)
        self.assertFalse(args.split_on_punctuation)
        self.assertEqual(args.thresholds, [0.68])
        self.assertEqual(args.short_seconds, 0.9)


if __name__ == "__main__":
    unittest.main()
