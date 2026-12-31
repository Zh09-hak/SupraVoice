import unittest

import numpy as np

from supravoice.registry import SpeakerRegistryError, create_speaker_registry, enroll_embedding
from supravoice.registry_pipeline import (
    combine_group_embeddings,
    enroll_group_embedding,
    match_group_embedding,
)


def profile():
    return {
        "backend": "test",
        "model_id": "synthetic-speaker-model",
        "revision": "1",
        "embedding_dimension": 3,
        "sample_rate_hz": 16000,
        "normalization": "l2",
        "preprocessing_profile_id": "synthetic-mono-v1",
    }


class RegistryPipelineTests(unittest.TestCase):
    def setUp(self):
        self.model = profile()
        self.empty = create_speaker_registry(self.model)

    def test_short_group_is_never_matched(self):
        result = match_group_embedding(
            self.empty, [1.0, 0.0, 0.0],
            duration_seconds=0.4, minimum_group_seconds=1.0,
            model_profile=self.model, similarity_threshold=0.5,
        )
        self.assertEqual(result["status"], "too_little_speech")
        self.assertIsNone(result["speaker_id"])

    def test_duration_rounding_at_minimum_is_accepted(self):
        registry = enroll_embedding(
            self.empty, speaker_id="speaker_a", display_name="Speaker A",
            embedding=[1.0, 0.0, 0.0], duration_seconds=5.0,
            model_profile=self.model,
        )
        result = match_group_embedding(
            registry, [1.0, 0.0, 0.0],
            duration_seconds=4.0 - 1e-7,
            minimum_group_seconds=4.0,
            model_profile=self.model,
        )
        self.assertEqual(result["status"], "uncalibrated")
        self.assertEqual(result["top_candidate_id"], "speaker_a")

    def test_group_materially_below_minimum_remains_too_short(self):
        result = match_group_embedding(
            self.empty, [1.0, 0.0, 0.0],
            duration_seconds=4.0 - 1e-4,
            minimum_group_seconds=4.0,
            model_profile=self.model,
        )
        self.assertEqual(result["status"], "too_little_speech")

    def test_empty_registry_is_not_enrolled(self):
        result = match_group_embedding(
            self.empty, [1.0, 0.0, 0.0],
            duration_seconds=5.0, model_profile=self.model,
            similarity_threshold=0.5,
        )
        self.assertEqual(result["status"], "not_enrolled")
        self.assertIsNone(result["speaker_id"])

    def test_registry_only_ranks_without_calibrated_threshold(self):
        registry = enroll_embedding(
            self.empty, speaker_id="speaker_a", display_name="Speaker A",
            embedding=[1.0, 0.0, 0.0], duration_seconds=5.0,
            model_profile=self.model,
        )
        result = match_group_embedding(
            registry, [0.99, 0.01, 0.0],
            duration_seconds=5.0, model_profile=self.model,
        )
        self.assertEqual(result["status"], "uncalibrated")
        self.assertEqual(result["top_candidate_id"], "speaker_a")
        self.assertIsNone(result["speaker_id"])

    def test_calibrated_match_returns_canonical_id(self):
        registry = enroll_embedding(
            self.empty, speaker_id="speaker_a", display_name="Speaker A",
            embedding=[1.0, 0.0, 0.0], duration_seconds=5.0,
            model_profile=self.model,
        )
        registry = enroll_embedding(
            registry, speaker_id="speaker_b", display_name="Speaker B",
            embedding=[0.0, 1.0, 0.0], duration_seconds=5.0,
            model_profile=self.model,
        )
        result = match_group_embedding(
            registry, [1.0, 0.01, 0.0],
            duration_seconds=5.0, model_profile=self.model,
            similarity_threshold=0.8, minimum_margin=0.1,
        )
        self.assertEqual(result["status"], "matched")
        self.assertEqual(result["speaker_id"], "speaker_a")

    def test_uncertain_group_stays_ambiguous(self):
        registry = enroll_embedding(
            self.empty, speaker_id="speaker_a", display_name="Speaker A",
            embedding=[1.0, 0.0, 0.0], duration_seconds=5.0,
            model_profile=self.model,
        )
        registry = enroll_embedding(
            registry, speaker_id="speaker_b", display_name="Speaker B",
            embedding=[0.99, 0.1, 0.0], duration_seconds=5.0,
            model_profile=self.model,
        )
        result = match_group_embedding(
            registry, [1.0, 0.05, 0.0],
            duration_seconds=5.0, model_profile=self.model,
            similarity_threshold=0.8, minimum_margin=0.05,
        )
        self.assertEqual(result["status"], "ambiguous")
        self.assertIsNone(result["speaker_id"])

    def test_combines_group_embeddings_weighted_by_speech_duration(self):
        combined = combine_group_embeddings([
            {"group_id": "speaker_1", "embedding": [1.0, 0.0, 0.0], "duration_seconds": 1.0},
            {"group_id": "speaker_4", "embedding": [0.0, 1.0, 0.0], "duration_seconds": 3.0},
        ])
        self.assertEqual(combined["group_id"], "speaker_1+speaker_4")
        self.assertEqual(combined["duration_seconds"], 4.0)
        self.assertTrue(np.allclose(
            combined["embedding"],
            np.asarray([1.0, 3.0, 0.0]) / np.sqrt(10.0),
        ))

    def test_combined_group_enrollment_prevents_reusing_any_component(self):
        combined = combine_group_embeddings([
            {"group_id": "speaker_1", "embedding": [1.0, 0.0, 0.0], "duration_seconds": 2.0},
            {"group_id": "speaker_2", "embedding": [0.9, 0.1, 0.0], "duration_seconds": 2.0},
        ])
        registry = enroll_group_embedding(
            self.empty,
            speaker_id="speaker_a",
            display_name="Speaker A",
            embedding=combined["embedding"],
            duration_seconds=combined["duration_seconds"],
            model_profile=self.model,
            scene_id="scene_x",
            asset_id="asset_x",
            group_id=combined["group_id"],
        )
        with self.assertRaisesRegex(SpeakerRegistryError, "already enrolled"):
            enroll_group_embedding(
                registry,
                speaker_id="speaker_a",
                display_name="Speaker A",
                embedding=[1.0, 0.0, 0.0],
                duration_seconds=2.0,
                model_profile=self.model,
                scene_id="scene_x",
                asset_id="asset_x",
                group_id="speaker_2",
            )

    def test_rejects_duplicate_source_group_enrollment(self):
        registry = enroll_group_embedding(
            self.empty, speaker_id="speaker_a", display_name="Speaker A",
            embedding=[1.0, 0.0, 0.0], duration_seconds=8.0,
            model_profile=self.model, scene_id="scene_x", asset_id="asset_x",
            group_id="speaker_4",
        )
        with self.assertRaisesRegex(SpeakerRegistryError, "already enrolled"):
            enroll_group_embedding(
                registry, speaker_id="speaker_a", display_name="Speaker A",
                embedding=[1.0, 0.0, 0.0], duration_seconds=8.0,
                model_profile=self.model, scene_id="scene_x", asset_id="asset_x",
                group_id="speaker_4",
            )

    def test_group_enrollment_preserves_source_group_provenance(self):
        result = enroll_group_embedding(
            self.empty,
            speaker_id="speaker_a",
            display_name="Speaker A",
            embedding=[1.0, 0.0, 0.0],
            duration_seconds=8.0,
            model_profile=self.model,
            scene_id="scene_x",
            asset_id="asset_x",
            group_id="speaker_4",
        )
        enrollment = result["speakers"]["speaker_a"]["enrollments"][0]
        self.assertEqual(enrollment["scene_id"], "scene_x")
        self.assertEqual(enrollment["asset_id"], "asset_x")
        self.assertEqual(enrollment["source_group_id"], "speaker_4")
        self.assertEqual(enrollment["duration_seconds"], 8.0)


if __name__ == "__main__":
    unittest.main()
