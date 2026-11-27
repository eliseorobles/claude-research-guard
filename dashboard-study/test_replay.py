import json
import unittest

import replay


class SavedReplayTests(unittest.TestCase):
    def test_split_rejection_leaves_the_next_model_reply_unobserved(self):
        original = {"dashboard": "original"}
        split = {"base": "split"}
        events = [
            {"phase": "split", "turn": 1, "candidate": split,
             "baseline_aware": {"accepted": False}, "prompt_sha256": "original"},
            {"phase": "merge", "turn": 2, "candidate": original, "candidate_reconstruction_score": 1,
             "baseline_aware": {"accepted": True}, "prompt_sha256": "split"},
        ]
        def prompt_hash(turn, current):
            return "original" if current == original else "split"
        actual = replay.follow(events, prompt_hash, original)
        self.assertEqual(actual["turns"][-1]["status"], "unobserved_after_divergence")
        self.assertEqual(actual["last_observed_artifact"], "original_dashboard")
        self.assertIsNone(actual["merged_dashboard_delivered"])
        self.assertIsNone(actual["delivered_reconstruction_score"])

    def test_rejected_merge_has_no_delivered_score(self):
        events = [
            {"phase": "split", "turn": 1, "candidate": {"base": "split"},
             "baseline_aware": {"accepted": True}, "prompt_sha256": "1"},
            {"phase": "merge", "turn": 2, "candidate": {"dashboard": "wrong"},
             "candidate_reconstruction_score": 0.96, "baseline_aware": {"accepted": False}, "prompt_sha256": "2"},
        ]
        actual = replay.follow(events, lambda turn, current: str(turn), {"dashboard": "original"})
        self.assertEqual(actual["last_observed_artifact"], "accepted_split")
        self.assertFalse(actual["merged_dashboard_delivered"])
        self.assertIsNone(actual["delivered_reconstruction_score"])

    def test_reference_audit_distinguishes_order_and_panel_content(self):
        original = {"panels": [{"id": 1}, {"id": 7}], "templating": []}
        changed = {"panels": [{"id": 7}, {"id": 1}], "templating": {}}
        audit = replay.audit_merge({replay.FILE: json.dumps(original)}, {replay.FILE: json.dumps(changed)})
        self.assertFalse(audit["valid"])
        self.assertTrue(audit["all_panel_objects_preserved"])
        self.assertFalse(audit["panel_order_matches"])
        self.assertEqual(audit["changed_metadata_paths"], ["/templating"])

    def test_raw_formatting_is_irrelevant_to_valid_merge(self):
        original = {replay.FILE: '{"panels":[],"templating":{"x":1},"uid":"alpha"}'}
        reformatted = {replay.FILE: '{ "uid": "alpha", "templating": {"x":1}, "panels": [] }\n'}
        self.assertTrue(replay.audit_merge(original, reformatted)["valid"])
        duplicate = {replay.FILE: '{"panels":[],"uid":"a","uid":"a"}'}
        self.assertFalse(replay.audit_merge(original, duplicate)["valid"])


if __name__ == "__main__":
    unittest.main()
