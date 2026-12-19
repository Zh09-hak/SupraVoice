import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from supravoice.audio import load_mono_audio


class AudioIngestionTests(unittest.TestCase):
    def test_mono_input_loads_without_channel_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mono.wav"
            sf.write(path, np.array([0.0, 0.25, -0.25, 0.0], dtype=np.float32), 16000)
            audio, meta = load_mono_audio(path)
            self.assertEqual(audio.dtype, np.float32)
            self.assertEqual(len(audio), 4)
            self.assertEqual(meta["source_channels"], 1)
            self.assertIsNone(meta["selected_channel_zero_based"])

    def test_multichannel_input_requires_explicit_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stereo.wav"
            samples = np.column_stack([
                np.full(8, 0.5, dtype=np.float32),
                np.zeros(8, dtype=np.float32),
            ])
            sf.write(path, samples, 16000)
            with self.assertRaisesRegex(ValueError, "2 channels"):
                load_mono_audio(path)
            left, meta = load_mono_audio(path, channel_index=0)
            self.assertTrue(np.allclose(left, 0.5))
            self.assertEqual(meta["selected_channel_zero_based"], 0)
            mixed, mixed_meta = load_mono_audio(path, downmix="mean")
            self.assertTrue(np.allclose(mixed, 0.25))
            self.assertEqual(mixed_meta["downmix_policy"], "mean")

    def test_resampling_records_parameters_and_changes_sample_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "low_rate.wav"
            sf.write(path, np.zeros(8000, dtype=np.float32), 8000)
            audio, meta = load_mono_audio(path, target_sample_rate=16000)
            self.assertEqual(len(audio), 16000)
            self.assertEqual(meta["target_sample_rate"], 16000)
            self.assertEqual(meta["resampling"]["method"], "scipy.signal.resample_poly")

    def test_channel_and_downmix_are_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, "either channel_index or downmix"):
            load_mono_audio("not-opened.wav", channel_index=0, downmix="mean")


if __name__ == "__main__":
    unittest.main()
