import unittest

from scripts.supravoice_runtime_check import choose_embedding_interval


class RuntimeCheckTests(unittest.TestCase):
    def test_selects_longest_usable_dialogue_turn(self):
        words = [
            {"word": "Hello", "start": 0.1, "end": 0.4},
            {"word": "there.", "start": 0.45, "end": 0.9},
            {"word": "This", "start": 1.8, "end": 2.1},
            {"word": "is", "start": 2.12, "end": 2.25},
            {"word": "longer.", "start": 2.27, "end": 3.4},
        ]
        interval = choose_embedding_interval(
            words,
            pause_seconds=0.3,
            split_on_punctuation=True,
            minimum_seconds=0.8,
        )
        self.assertEqual(interval, (1.8, 3.4))

    def test_returns_none_when_no_turn_is_long_enough(self):
        words = [
            {"word": "Yes.", "start": 0.1, "end": 0.35},
            {"word": "No.", "start": 1.2, "end": 1.45},
        ]
        interval = choose_embedding_interval(
            words,
            pause_seconds=0.3,
            split_on_punctuation=True,
            minimum_seconds=0.8,
        )
        self.assertIsNone(interval)


if __name__ == "__main__":
    unittest.main()
