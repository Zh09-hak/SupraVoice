import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.supravoice_eres2net_cross_scene_validation import (
    Anchor,
    collect_anchors,
    gallery_evaluation,
    pairwise,
    threshold_sweep,
)


class ERes2NetCrossSceneValidationTests(unittest.TestCase):
    def test_pairwise_separates_same_and_different_speaker_pairs(self):
        anchors = [
            Anchor("a1", "scene1", "lincoln", "Lincoln", "scene1", 0, 2, "direct", "ref.csv", "a1"),
            Anchor("a2", "scene1", "lincoln", "Lincoln", "scene1", 3, 5, "direct", "ref.csv", "a2"),
            Anchor("b1", "scene2", "donovan", "Donovan", "scene2", 0, 2, "direct", "ref.csv", "b1"),
            Anchor("a3", "scene3", "lincoln", "Lincoln", "scene3", 0, 2, "direct", "ref.csv", "a3"),
        ]
        vectors = {
            "a1": np.array([1.0, 0.0], dtype=np.float32),
            "a2": np.array([0.98, 0.2], dtype=np.float32) / np.linalg.norm([0.98, 0.2]),
            "b1": np.array([0.0, 1.0], dtype=np.float32),
            "a3": np.array([1.0, 0.05], dtype=np.float32) / np.linalg.norm([1.0, 0.05]),
        }
        rows, summary = pairwise(anchors, vectors)
        self.assertEqual(len(rows), 6)
        self.assertEqual(summary["same_speaker_same_scene"]["count"], 1)
        self.assertEqual(summary["same_speaker_cross_scene"]["count"], 2)
        self.assertEqual(summary.get("different_speaker_same_scene", {"count": 0})["count"], 0)
        self.assertEqual(summary["different_speaker_cross_scene"]["count"], 3)

    def test_scene1_gallery_ranks_known_and_keeps_unseen_speaker_open_set(self):
        anchors = [
            Anchor("g1", "scene1", "lincoln", "Lincoln", "scene1", 0, 3, "direct", "ref.csv", "g1"),
            Anchor("g2", "scene1", "donovan", "Donovan", "scene1", 4, 7, "direct", "ref.csv", "g2"),
            Anchor("q1", "scene2", "lincoln", "Lincoln", "scene2", 0, 2, "direct", "ref.csv", "q1"),
            Anchor("q2", "scene3", "cassandra", "Cassandra", "scene3", 0, 2, "direct", "ref.csv", "q2"),
        ]
        vectors = {
            "g1": np.array([1.0, 0.0], dtype=np.float32),
            "g2": np.array([0.0, 1.0], dtype=np.float32),
            "q1": np.array([0.99, 0.01], dtype=np.float32) / np.linalg.norm([0.99, 0.01]),
            "q2": np.array([0.0, -1.0], dtype=np.float32),
        }
        rows, summary = gallery_evaluation(anchors, vectors)
        self.assertEqual(summary["gallery_speaker_count"], 2)
        self.assertEqual(summary["known_speaker_query_count"], 1)
        self.assertEqual(summary["known_speaker_top1_accuracy"], 1.0)
        self.assertEqual(summary["open_set_unknown_query_count"], 1)
        statuses = {row["query_anchor_id"]: row["posthoc_status"] for row in rows}
        self.assertEqual(statuses["q1"], "known_correct")
        self.assertEqual(statuses["q2"], "open_set_unknown")
        self.assertTrue(all(row["decision"] == "rank_only_no_identity_assignment" for row in rows))

    def test_threshold_sweep_counts_unknown_false_accepts_separately(self):
        queries = [
            {"is_gallery_known_speaker": "true", "top_cosine": 0.91, "top1_correct": "true"},
            {"is_gallery_known_speaker": "true", "top_cosine": 0.88, "top1_correct": "false"},
            {"is_gallery_known_speaker": "false", "top_cosine": 0.42, "top1_correct": ""},
        ]
        rows = threshold_sweep(queries)
        high = next(row for row in rows if row["threshold"] == 0.9)
        low = next(row for row in rows if row["threshold"] == 0.4)
        self.assertEqual(high["true_positive_known"], 1)
        self.assertEqual(high["false_positive_total"], 0)
        self.assertEqual(high["false_negative_known"], 1)
        self.assertEqual(low["unknown_false_accepts"], 1)
        self.assertEqual(low["false_positive_total"], 2)

    def test_collect_anchors_uses_manual_rows_and_exact_speaker_aliases(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            catalog_path = root / "catalog.json"
            catalog_path.write_text(json.dumps({
                "schema_version": 1,
                "speakers": [
                    {"speaker_id": "lincoln", "display_name": "Lincoln", "aliases": []},
                    {"speaker_id": "senator_blake", "display_name": "Senator Blake", "aliases": ["Senator Blade"]},
                ],
            }), encoding="utf-8")
            scene1 = root / "scene1.csv"
            scene2 = root / "scene2.csv"
            scene3 = root / "scene3.csv"
            self._write(scene1, [
                {"utterance_id": "GT1", "alignment_status": "manual_verified",
                 "reference_type": "single_speaker_speech", "character_names": "Lincoln",
                 "start": "1.0", "end": "3.0"},
                {"utterance_id": "GT2", "alignment_status": "auto_matched",
                 "reference_type": "single_speaker_speech", "character_names": "Lincoln",
                 "start": "4.0", "end": "6.0"},
                {"utterance_id": "GT3", "alignment_status": "manual_verified",
                 "reference_type": "speech_overlap_multi_speaker", "character_names": "Lincoln; Senator Blake",
                 "start": "7.0", "end": "10.0"},
            ])
            self._write(scene2, [
                {"anchor_id": "S1_CONTROL", "identity_verified": "yes", "scene_id": "scene1",
                 "source_key": "scene1", "character_id": "Lincoln", "start_seconds": "1.0",
                 "end_seconds": "3.0", "acoustic_condition": "direct"},
                {"anchor_id": "S2_LIN", "identity_verified": "yes", "scene_id": "scene2",
                 "source_key": "scene2", "character_id": "Lincoln", "start_seconds": "1.0",
                 "end_seconds": "3.0", "acoustic_condition": "direct"},
            ])
            self._write(scene3, [
                {"utterance_id": "T001", "alignment_status": "manual_verified",
                 "reference_type": "single_speaker_speech", "character_names": "Senator Blade",
                 "start": "2.0", "end": "4.0"},
            ])
            anchors, inventory = collect_anchors(scene1, scene2, scene3, catalog_path, 1.5)
            self.assertEqual([item.anchor_id for item in anchors], ["scene1_GT1", "S2_LIN", "scene3_T001"])
            self.assertEqual(anchors[-1].speaker_id, "senator_blake")
            self.assertEqual(inventory["anchors_by_scene"], {"scene1": 1, "scene2": 1, "scene3": 1})
            self.assertEqual(inventory["exclusions"]["scene1_unreviewed"], 1)
            self.assertEqual(inventory["exclusions"]["scene1_overlap_or_event"], 1)
            self.assertEqual(inventory["exclusions"]["scene2_non_scene2_manifest_row"], 1)

    @staticmethod
    def _write(path, rows):
        with path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    unittest.main()
