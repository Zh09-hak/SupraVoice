import json
import subprocess
import tempfile
import unittest

import numpy as np
import soundfile as sf
from pathlib import Path
from unittest.mock import patch

from supravoice.media import (MediaInputError, load_source_mono_audio, map_interval_to_source_timeline,
                              probe_media, select_audio_stream)


class MediaStreamSelectionTests(unittest.TestCase):
    def setUp(self):
        self.probe = {
            "streams": [
                {"index": 0, "codec_type": "video", "codec_name": "h264"},
                {"index": 1, "codec_type": "audio", "codec_name": "aac", "tags": {"language": "eng"}},
                {"index": 2, "codec_type": "audio", "codec_name": "aac", "tags": {"language": "rus"}},
            ],
            "format": {"format_name": "matroska,webm"},
        }

    def test_requires_explicit_selection_when_multiple_audio_streams_exist(self):
        with self.assertRaisesRegex(MediaInputError, "Specify --audio-stream-index"):
            select_audio_stream(self.probe)

    def test_selects_requested_absolute_stream_index(self):
        stream = select_audio_stream(self.probe, requested_index=2)
        self.assertEqual(stream["tags"]["language"], "rus")

    def test_rejects_non_audio_or_missing_stream_index(self):
        with self.assertRaisesRegex(MediaInputError, "not present"):
            select_audio_stream(self.probe, requested_index=0)

    def test_single_audio_stream_can_be_selected_automatically(self):
        probe = {"streams": [{"index": 4, "codec_type": "audio"}]}
        self.assertEqual(select_audio_stream(probe)["index"], 4)

    def test_soundfile_audio_preserves_explicit_timeline_offset(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audio.wav"
            samples = np.zeros(1600, dtype=np.float32)
            sf.write(path, samples, 16000)
            audio, metadata = load_source_mono_audio(path, time_offset_seconds=0.375)
        self.assertEqual(len(audio), 1600)
        self.assertEqual(metadata["audio_stream_start_time_seconds"], 0.0)
        self.assertEqual(metadata["additional_time_offset_seconds"], 0.375)
        self.assertEqual(metadata["timeline_offset_seconds"], 0.375)

    def test_rejects_non_finite_timeline_offset(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audio.wav"
            sf.write(path, np.zeros(10, dtype=np.float32), 16000)
            with self.assertRaisesRegex(ValueError, "must be finite"):
                load_source_mono_audio(path, time_offset_seconds=float("nan"))


    def test_ffmpeg_stream_start_time_and_manual_offset_are_combined(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "video.mkv"
            source.write_bytes(b"fixture")
            probe = {
                "streams": [{
                    "index": 2,
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "sample_rate": "16000",
                    "channels": 1,
                    "start_time": "0.479",
                    "tags": {"language": "eng"},
                }],
                "format": {"format_name": "matroska"},
            }

            def fake_run(command, capture_output, text, check):
                output_path = Path(command[-1])
                sf.write(output_path, np.zeros(1600, dtype=np.float32), 16000, subtype="FLOAT")
                return subprocess.CompletedProcess(args=command, returncode=0, stdout="", stderr="")

            with patch("supravoice.media.probe_media", return_value=probe):
                with patch("supravoice.media.subprocess.run", side_effect=fake_run) as run_mock:
                    audio, metadata = load_source_mono_audio(
                        source,
                        audio_stream_index=2,
                        time_offset_seconds=0.1,
                        ffmpeg_binary="fake-ffmpeg",
                    )
            self.assertEqual(len(audio), 1600)
            self.assertAlmostEqual(metadata["audio_stream_start_time_seconds"], 0.479)
            self.assertAlmostEqual(metadata["additional_time_offset_seconds"], 0.1)
            self.assertAlmostEqual(metadata["timeline_offset_seconds"], 0.579)
            command = run_mock.call_args.args[0]
            self.assertIn("0:2", command)

    def test_maps_intervals_back_to_original_media_timeline(self):
        start, end = map_interval_to_source_timeline(
            2.0, 3.25, {"timeline_offset_seconds": 0.479}
        )
        self.assertAlmostEqual(start, 2.479)
        self.assertAlmostEqual(end, 3.729)

    def test_rejects_invalid_timeline_intervals(self):
        with self.assertRaisesRegex(ValueError, "Expected"):
            map_interval_to_source_timeline(3.0, 2.0, {"timeline_offset_seconds": 0.0})

    def test_probe_media_parses_ffprobe_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "video.mkv"
            path.write_bytes(b"fixture")
            completed = subprocess.CompletedProcess(
                args=["ffprobe"], returncode=0,
                stdout=json.dumps(self.probe), stderr=""
            )
            with patch("supravoice.media.subprocess.run", return_value=completed):
                result = probe_media(path)
            self.assertEqual(result["format"]["format_name"], "matroska,webm")


if __name__ == "__main__":
    unittest.main()
