import unittest

import numpy as np

from supravoice.clustering import cluster_embeddings, cluster_two_stage
from supravoice.embeddings import extract_embedding
from supravoice.segmentation import turns_from_words


class _FakeStream:
    def __init__(self, owner):
        self.owner = owner
        self.audio = None
        self.sample_rate = None

    def accept_waveform(self, sample_rate, audio):
        self.sample_rate = sample_rate
        self.audio = np.asarray(audio)

    def input_finished(self):
        return None


class _FakeExtractor:
    def __init__(self, result):
        self.result = np.asarray(result, dtype=np.float64)
        self.stream = None

    def create_stream(self):
        self.stream = _FakeStream(self)
        return self.stream

    def compute(self, stream):
        self.stream = stream
        return self.result


class EmbeddingTests(unittest.TestCase):
    def test_extracts_and_normalizes_embedding(self):
        extractor = _FakeExtractor([3.0, 4.0])
        audio = np.linspace(-1.0, 1.0, 16000, dtype=np.float32)
        vector = extract_embedding(extractor, audio, 0.0, 0.5)
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1.0)
        self.assertEqual(extractor.stream.sample_rate, 16000)
        self.assertEqual(len(extractor.stream.audio), 8000)

    def test_rejects_interval_outside_audio(self):
        extractor = _FakeExtractor([1.0, 0.0])
        with self.assertRaisesRegex(ValueError, "outside"):
            extract_embedding(extractor, np.zeros(100), 0.0, 1.0)

    def test_rejects_zero_embedding(self):
        extractor = _FakeExtractor([0.0, 0.0])
        with self.assertRaisesRegex(ValueError, "zero vector"):
            extract_embedding(extractor, np.ones(16000), 0.0, 0.5)


class SegmentationTests(unittest.TestCase):
    def test_splits_by_pause_and_punctuation(self):
        words = [
            {"word": "Hello.", "start": 0.0, "end": 0.3},
            {"word": "There", "start": 0.31, "end": 0.6},
            {"word": "Again", "start": 1.2, "end": 1.5},
        ]
        self.assertEqual(
            turns_from_words(words, pause_seconds=0.5),
            [(0.0, 0.3), (0.31, 0.6), (1.2, 1.5)],
        )

    def test_sorts_without_mutating_input(self):
        words = [
            {"text": "world", "start": 0.5, "end": 0.8},
            {"text": "Hello", "start": 0.0, "end": 0.4},
        ]
        original = list(words)
        self.assertEqual(turns_from_words(words, pause_seconds=1.0), [(0.0, 0.8)])
        self.assertEqual(words, original)

    def test_rejects_invalid_interval(self):
        with self.assertRaisesRegex(ValueError, "Invalid word interval"):
            turns_from_words([{"word": "bad", "start": 1, "end": 0.5}])


class ClusteringTests(unittest.TestCase):
    def test_identical_vectors_share_cluster(self):
        vectors = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        labels = cluster_embeddings(vectors, threshold=0.2)
        self.assertEqual(labels[0], labels[1])
        self.assertNotEqual(labels[0], labels[2])

    def test_single_vector_is_one_cluster(self):
        labels = cluster_embeddings(np.array([[2.0, 1.0]]), threshold=0.4)
        self.assertEqual(labels.tolist(), [1])

    def test_two_stage_attaches_short_turn_to_nearest_long_cluster(self):
        vectors = np.array([
            [1.0, 0.0],
            [0.99, 0.01],
            [0.0, 1.0],
        ])
        durations = np.array([2.0, 2.0, 0.3])
        labels, similarities = cluster_two_stage(
            vectors, durations, threshold=0.2, short_seconds=0.8
        )
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[2], labels[0])
        self.assertTrue(np.all(np.isfinite(similarities)))

    def test_rejects_length_mismatch(self):
        with self.assertRaisesRegex(ValueError, "durations length"):
            cluster_two_stage(np.array([[1.0, 0.0]]), np.array([1.0, 2.0]), 0.5, 0.8)


if __name__ == "__main__":
    unittest.main()
