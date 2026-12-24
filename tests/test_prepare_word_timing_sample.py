import unittest
from scripts.supravoice_prepare_word_timing_sample import select_word_timing_sample


class PrepareWordTimingSampleTests(unittest.TestCase):
    def test_selection_is_deterministic_and_partitions_are_disjoint(self):
        words = []
        for bin_index in range(10):
            for item_index in range(20):
                start = bin_index * 10 + item_index * 0.1
                words.append({
                    "key": (f"L{bin_index}_{item_index}", 0),
                    "line_id": f"L{bin_index}_{item_index}",
                    "word_index": 0,
                    "token": "word",
                    "prediction_start": start,
                    "prediction_end": start + 0.15,
                    "alignment_score": item_index / 20,
                    "line_start": start,
                    "line_end": start + 0.5,
                    "transcript_text": "word",
                })
        one, manifest_one = select_word_timing_sample(
            words, audio_duration=100, representative_count=20,
            challenge_count=8, time_bins=10, seed=41,
        )
        two, manifest_two = select_word_timing_sample(
            words, audio_duration=100, representative_count=20,
            challenge_count=8, time_bins=10, seed=41,
        )
        self.assertEqual([(x["key"], x["sample_partition"]) for x in one],
                         [(x["key"], x["sample_partition"]) for x in two])
        self.assertEqual(manifest_one, manifest_two)
        self.assertEqual(len(one), 28)
        self.assertEqual(sum(x["sample_partition"] == "representative" for x in one), 20)
        self.assertEqual(sum(x["sample_partition"] == "challenge" for x in one), 8)
        self.assertEqual(len({x["key"] for x in one}), len(one))


if __name__ == "__main__":
    unittest.main()
