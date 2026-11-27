import unittest
import json

from forward import DASHBOARD, PGN, chess_checks, dashboard_checks


class ForwardChecksTest(unittest.TestCase):
    def test_chess_checks_order_and_distinguishes_missing_descriptions(self):
        source = {PGN: '1. e4 { [%eval 0.25] } 1... c6 { [%eval #-2] }'}
        text = '1. e4 { space was:+0.250 } 1... c6 { weak king was:#-2 }\n=== IMBALANCES ===\nThe center changed.'
        self.assertTrue(chess_checks(source, {PGN: text})["all_measured_requirements"])
        self.assertFalse(chess_checks(source, {PGN: text.replace("space was", "was")})["all_measured_requirements"])
        self.assertEqual(chess_checks(source, {PGN: text.replace("e4", "d4")})["correct_position_move_and_value"], 1)
        self.assertFalse(chess_checks(source, source)["all_measured_requirements"])

    def test_dashboard_preserves_payloads_and_split_groups(self):
        panel = {"id": 1, "type": "stat", "title": "count", "targets": [1, 2]}
        seed = {DASHBOARD: json.dumps({"uid": "sample", "panels": [panel]})}
        candidate = {"base.json": '{"uid":"sample"}', "stat_panels.json": json.dumps({"panels": [panel]}),
                     "timeseries_panels.json": "[]", "table_panels.json": "[]"}
        self.assertTrue(dashboard_checks(seed, candidate)["all_measured_requirements"])
        wrong_group = dict(candidate, **{"stat_panels.json": "[]", "table_panels.json": candidate["stat_panels.json"]})
        self.assertEqual(dashboard_checks(seed, wrong_group)["ids_in_correct_type_files"], 0)
        changed = dict(candidate, **{"stat_panels.json": json.dumps([{**panel, "targets": [2, 1]}])})
        result = dashboard_checks(seed, changed)
        self.assertEqual(result["ids_in_correct_type_files"], 1)
        self.assertEqual(result["exact_panel_bodies_in_correct_type_files"], 0)
        self.assertFalse(dashboard_checks(seed, {**candidate, "base.json": '{"uid":"bad","uid":"sample"}'})["all_measured_requirements"])


if __name__ == "__main__":
    unittest.main()
