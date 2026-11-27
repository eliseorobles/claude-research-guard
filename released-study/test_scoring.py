from pathlib import Path
import tempfile
import unittest
import json

import scoring


class OfflineScoringTests(unittest.TestCase):
    def test_panel_reordering_is_distinct_from_losing_panel_fields(self):
        panels = [{"id": 9, "type": "timeseries"}, {"id": 3, "type": "stat"}]
        original = {"x.json": json.dumps({"panels": panels})}
        recovered = {"x.json": json.dumps({"panels": list(reversed(panels))})}
        details = scoring.recovery_details("json1", original, recovered, {})
        self.assertEqual(details["changed_reference_top_level_keys"], ["panels"])
        self.assertEqual(details["identical_panels_by_id"], 2)
        self.assertFalse(details["panel_order_preserved"])

    def test_chess_free_text_can_change_while_eval_markers_match(self):
        original = {"game.pgn": "1. e4 { [%eval 0.2] } *"}
        extra = {"game.pgn": "1. e4 { space [%eval 0.2] } *"}
        metrics = {"metrics": {"move_sequence_score": 1.0, "ref_move_count": 1}}
        details = scoring.recovery_details("chess5", original, extra, metrics)
        self.assertTrue(details["all_eval_markers_match_in_order"])
        self.assertEqual(details["changed_comments_ignoring_whitespace"], 1)

    def test_capabilities_are_confined_to_pilot(self):
        statuses = scoring.capabilities()
        self.assertEqual(len(statuses), 48)
        self.assertEqual(statuses["python"]["status"], "unavailable")
        self.assertEqual(statuses["makefile"]["status"], "unavailable")
        self.assertEqual(scoring.capability("../other", None)["status"], "unavailable")

    def test_modified_upstream_is_rejected_before_import(self):
        with tempfile.TemporaryDirectory() as folder:
            domains = Path(folder) / "domains"
            domains.mkdir()
            (domains / "domain_json.py").write_text("# a different revision\n")
            self.assertEqual(scoring.capability("json", folder)["status"], "unavailable")

    @unittest.skipUnless(scoring.capability("json", None)["status"] == "ready", "Install pilot scorer requirements.")
    def test_json_recovery_and_missing_file(self):
        seed = {"a.json": '{"x":1,"y":2}'}
        self.assertEqual(scoring.score("json", "json1", seed, seed)["metrics"]["score"], 1)
        self.assertLess(scoring.score("json", "json1", seed, {"a.json": '{"x":1}'})["metrics"]["score"], 1)
        missing = scoring.score("json", "json1", seed, {"other.json": "{}"})
        self.assertEqual(missing["status"], "context_mismatch")
        self.assertNotIn("metrics", missing)
        invalid = scoring.score("json", "json1", seed, {"../a.json": "{}"})
        self.assertEqual(invalid["status"], "error")

    @unittest.skipUnless(scoring.capability("chess", None)["status"] == "ready", "Install pilot scorer requirements.")
    def test_chess_preserves_and_detects_loss(self):
        seed = {"game.pgn": '[Result "*"]\n\n1. e4 e5 2. Nf3 Nc6 *\n'}
        self.assertAlmostEqual(scoring.score("chess", "chess5", seed, seed)["metrics"]["score"], 1.0)
        damaged = {"game.pgn": '[Result "*"]\n\n1. e4 e5 *\n'}
        result = scoring.score("chess", "chess5", seed, damaged)["metrics"]
        self.assertLess(result["score"], 1)
        self.assertEqual(result["gen_move_count"], 2)


if __name__ == "__main__":
    unittest.main()
