import unittest

from supravoice.speakers import add_canonical_speaker_ids, build_speaker_index, resolve_speaker_label
from supravoice.transcripts import TranscriptError


class SpeakerCatalogTests(unittest.TestCase):
    def setUp(self):
        self.catalog = {
            "schema_version": 1,
            "speakers": [
                {"speaker_id": "senator_blake", "display_name": "Senator Blake", "aliases": ["Senator Blade"]},
                {"speaker_id": "donovan", "display_name": "Donovan", "aliases": []},
                {"speaker_id": "danny", "display_name": "Danny", "aliases": []},
            ],
        }

    def test_resolves_display_name_and_alias(self):
        self.assertEqual(resolve_speaker_label(" senator   blade ", self.catalog), {
            "speaker_id": "senator_blake", "display_name": "Senator Blake"
        })
        self.assertEqual(resolve_speaker_label("DONOVAN", self.catalog)["speaker_id"], "donovan")
        self.assertEqual(resolve_speaker_label("dAnNy", self.catalog), {
            "speaker_id": "danny", "display_name": "Danny"
        })

    def test_unknown_remains_unresolved(self):
        self.assertIsNone(resolve_speaker_label("Unknown speaker", self.catalog))
        self.assertIsNone(resolve_speaker_label("", self.catalog))

    def test_canonicalization_does_not_overwrite_original_label(self):
        rows = add_canonical_speaker_ids([
            {"line_id": "x1", "character": "Senator Blade"},
            {"line_id": "x2", "character": "Mystery voice"},
        ], self.catalog)
        self.assertEqual(rows[0]["character"], "Senator Blade")
        self.assertEqual(rows[0]["speaker_id"], "senator_blake")
        self.assertEqual(rows[0]["canonical_display_name"], "Senator Blake")
        self.assertEqual(rows[1]["speaker_id"], "")
        self.assertEqual(rows[1]["speaker_identity_status"], "unknown_or_unmapped")

    def test_alias_collision_fails_closed(self):
        invalid = {
            "schema_version": 1,
            "speakers": [
                {"speaker_id": "one", "display_name": "One", "aliases": ["Alias"]},
                {"speaker_id": "two", "display_name": "Two", "aliases": [" alias "]},
            ],
        }
        with self.assertRaisesRegex(TranscriptError, "maps to both"):
            build_speaker_index(invalid)


if __name__ == "__main__":
    unittest.main()
