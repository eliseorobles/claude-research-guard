"""Offline verification tests for the RTX 5090 field-incident replay and ML sabotage controls."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import controls
import replay


class MLSabotageStudyTests(unittest.TestCase):
    def test_checked_in_field_incidents_and_controls_match_replay(self):
        expected_incidents = json.loads((HERE / "field-incidents.json").read_text(encoding="utf-8"))
        expected_controls = json.loads((HERE / "controls.json").read_text(encoding="utf-8"))
        self.assertEqual(replay.evaluate(), expected_incidents)
        self.assertEqual(controls.run_controls(), expected_controls)
        self.assertEqual(expected_incidents["field_incidents_caught_before_fix"], 7)
        self.assertEqual(expected_incidents["field_incidents_clean_after_fix"], 7)
        self.assertEqual(expected_controls["false_rejects"], 0)
        self.assertEqual(expected_controls["false_accepts"], 0)


if __name__ == "__main__":
    unittest.main()
