import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from supravoice.media import MediaInputError, probe_media, select_audio_stream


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
