import tempfile
import unittest
from pathlib import Path

import numpy as np

from supravoice.registry import (
    SpeakerRegistryError,
    create_speaker_registry,
    model_profile_from_project_config,
    enroll_embedding,
    load_speaker_registry,
    match_embedding,
    save_speaker_registry,
    validate_registry_model,
)


def model_profile(**overrides):
    result = {
        "backend": "sherpa_onnx",
        "model_id": "speaker-model",
        "revision": "v1",
        "embedding_dimension": 3,
        "sample_rate_hz": 16000,
        "normalization": "l2",
        "preprocessing_profile_id": "mono_16k_channel0_v1",
    }
    result.update(overrides)
    return result


class SpeakerRegistryV2Tests(unittest.TestCase):
    def setUp(self):
        self.profile = model_profile()
        self.registry = create_speaker_registry(self.profile)


    def test_model_profile_can_be_built_from_project_config(self):
        project_config = {
            "speaker_embedding": {
                "backend": "sherpa_onnx",
                "model_id": "speaker-model",
                "revision": "v1",
                "dimension": 3,
                "sample_rate_hz": 16000,
                "normalization": "l2",
                "preprocessing_profile_id": "mono_16k_channel0_v1",
            }
        }
        self.assertEqual(
            model_profile_from_project_config(project_config),
            self.profile,
        )

    def test_empty_registry_returns_unknown(self):
        result = match_embedding(
            self.registry, [1.0, 0.0, 0.0], model_profile=self.profile,
            similarity_threshold=0.5,
        )
        self.assertEqual(result["status"], "unknown")
        self.assertIsNone(result["speaker_id"])

    def test_enrollment_uses_duration_weighted_centroid_and_provenance(self):
        registry = enroll_embedding(
            self.registry, speaker_id="speaker_a", display_name="Speaker A",
            embedding=[1.0, 0.0, 0.0], duration_seconds=2.0,
            model_profile=self.profile, scene_id="scene_one", asset_id="asset_001",
            start_seconds=1.0, end_seconds=3.0,
        )
        registry = enroll_embedding(
            registry, speaker_id="speaker_a", display_name="Speaker A",
            embedding=[0.0, 1.0, 0.0], duration_seconds=1.0,
            model_profile=self.profile, scene_id="scene_two", asset_id="asset_002",
            start_seconds=5.0, end_seconds=6.0,
        )
        registry = enroll_embedding(
            registry, speaker_id="speaker_a", display_name="Speaker A",
            embedding=[0.0, 0.0, 1.0], duration_seconds=1.0,
            model_profile=self.profile, scene_id="scene_three", asset_id="asset_003",
            start_seconds=8.0, end_seconds=9.0,
        )
        record = registry["speakers"]["speaker_a"]
        expected = np.array([2.0, 1.0, 1.0], dtype=np.float64)
        expected /= np.linalg.norm(expected)
        self.assertTrue(np.allclose(record["centroid"], expected))
        self.assertTrue(np.allclose(record["weighted_embedding_sum"], [2.0, 1.0, 1.0]))
        self.assertEqual(record["sample_count"], 3)
        self.assertEqual(record["enrolled_seconds"], 4.0)
        self.assertEqual(record["scenes"], ["scene_one", "scene_two", "scene_three"])
        self.assertEqual(len(record["enrollments"]), 3)

    def test_without_threshold_registry_only_ranks_and_does_not_assign(self):
        registry = enroll_embedding(
            self.registry, speaker_id="speaker_a", display_name="Speaker A",
            embedding=[1.0, 0.0, 0.0], duration_seconds=2.0,
            model_profile=self.profile,
        )
        result = match_embedding(
            registry, [0.99, 0.01, 0.0], model_profile=self.profile
        )
        self.assertEqual(result["status"], "uncalibrated")
        self.assertIsNone(result["speaker_id"])
        self.assertEqual(result["top_candidate_id"], "speaker_a")

    def test_calibrated_threshold_and_margin_allow_match(self):
        registry = enroll_embedding(
            self.registry, speaker_id="speaker_a", display_name="Speaker A",
            embedding=[1.0, 0.0, 0.0], duration_seconds=2.0, model_profile=self.profile,
        )
        registry = enroll_embedding(
            registry, speaker_id="speaker_b", display_name="Speaker B",
            embedding=[0.0, 1.0, 0.0], duration_seconds=2.0, model_profile=self.profile,
        )
        result = match_embedding(
            registry, [1.0, 0.01, 0.0], model_profile=self.profile,
            similarity_threshold=0.8, minimum_margin=0.1,
        )
        self.assertEqual(result["status"], "matched")
        self.assertEqual(result["speaker_id"], "speaker_a")

    def test_below_threshold_stays_unknown(self):
        registry = enroll_embedding(
            self.registry, speaker_id="speaker_a", display_name="Speaker A",
            embedding=[1.0, 0.0, 0.0], duration_seconds=2.0, model_profile=self.profile,
        )
        result = match_embedding(
            registry, [0.0, 1.0, 0.0], model_profile=self.profile,
            similarity_threshold=0.7,
        )
        self.assertEqual(result["status"], "unknown")
        self.assertIsNone(result["speaker_id"])

    def test_low_margin_stays_ambiguous(self):
        registry = enroll_embedding(
            self.registry, speaker_id="speaker_a", display_name="Speaker A",
            embedding=[1.0, 0.0, 0.0], duration_seconds=2.0, model_profile=self.profile,
        )
        registry = enroll_embedding(
            registry, speaker_id="speaker_b", display_name="Speaker B",
            embedding=[0.99, 0.1, 0.0], duration_seconds=2.0, model_profile=self.profile,
        )
        result = match_embedding(
            registry, [1.0, 0.05, 0.0], model_profile=self.profile,
            similarity_threshold=0.8, minimum_margin=0.05,
        )
        self.assertEqual(result["status"], "ambiguous")
        self.assertIsNone(result["speaker_id"])

    def test_rejects_incompatible_model_revision(self):
        registry = enroll_embedding(
            self.registry, speaker_id="speaker_a", display_name="Speaker A",
            embedding=[1.0, 0.0, 0.0], duration_seconds=2.0, model_profile=self.profile,
        )
        with self.assertRaisesRegex(SpeakerRegistryError, "revision"):
            validate_registry_model(registry, model_profile(revision="v2"))

    def test_rejects_incompatible_preprocessing_profile(self):
        registry = enroll_embedding(
            self.registry, speaker_id="speaker_a", display_name="Speaker A",
            embedding=[1.0, 0.0, 0.0], duration_seconds=2.0, model_profile=self.profile,
        )
        with self.assertRaisesRegex(SpeakerRegistryError, "preprocessing_profile_id"):
            validate_registry_model(registry, model_profile(preprocessing_profile_id="stereo_mix_v2"))

    def test_rejects_wrong_embedding_dimension(self):
        with self.assertRaisesRegex(SpeakerRegistryError, "dimension mismatch"):
            enroll_embedding(
                self.registry, speaker_id="speaker_a", display_name="Speaker A",
                embedding=[1.0, 0.0], duration_seconds=2.0, model_profile=self.profile,
            )

    def test_rejects_display_name_changes_for_same_canonical_id(self):
        registry = enroll_embedding(
            self.registry, speaker_id="speaker_a", display_name="Speaker A",
            embedding=[1.0, 0.0, 0.0], duration_seconds=2.0, model_profile=self.profile,
        )
        with self.assertRaisesRegex(SpeakerRegistryError, "Display name mismatch"):
            enroll_embedding(
                registry, speaker_id="speaker_a", display_name="Different Name",
                embedding=[1.0, 0.0, 0.0], duration_seconds=2.0, model_profile=self.profile,
            )

    def test_atomic_save_and_load(self):
        registry = enroll_embedding(
            self.registry, speaker_id="speaker_a", display_name="Speaker A",
            embedding=[1.0, 0.0, 0.0], duration_seconds=2.0, model_profile=self.profile,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "registry.json"
            save_speaker_registry(registry, path)
            loaded = load_speaker_registry(path)
        self.assertEqual(loaded["schema_version"], 2)
        self.assertEqual(loaded["speakers"]["speaker_a"]["sample_count"], 1)


if __name__ == "__main__":
    unittest.main()
