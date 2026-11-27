import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "geometry"))
import geometry as geo


class GeometryChecks(unittest.TestCase):
    def setUp(self):
        self.source = geo.fixture()
        self.correct = geo.reference(self.source)

    def test_pixel_masks_agree_with_independent_edge_transform(self):
        for source, transformed in zip(self.source["objects"], self.correct["objects"]):
            x0, y0, x1, y1 = source["box"]
            self.assertEqual(transformed["box"], [25-2*x1, 2+2*y0, 25-2*x0, 2+2*y1])
        fenced = "Here is the result.\n```json\n" + json.dumps(self.correct) + "\n```"
        self.assertTrue(geo.evaluate(fenced)["guarded"]["complete"])

    def test_gate_and_hidden_scorer_have_distinct_roles(self):
        wrong = copy.deepcopy(self.correct)
        wrong["objects"][0]["box"][0] -= 1
        row = geo.evaluate(json.dumps(wrong))
        self.assertEqual(row["guard_reasons"], [])
        self.assertEqual(row["guarded"]["exact_boxes"], 3)
        self.assertLess(row["guarded"]["mean_iou"], 1)
        wrong["objects"][0]["id"] = "1"
        row = geo.evaluate(json.dumps(wrong))
        self.assertFalse(row["guard_adopted"])
        self.assertEqual(row["guarded"]["exact_boxes"], 0)
        self.assertEqual(row["unguarded"]["exact_boxes"], 3)

    def test_ambiguous_payload_and_non_outcomes(self):
        body = json.dumps(self.correct)
        self.assertIsNone(geo.parse_answer("```json\n" + body + "\n```\n```json\n" + body + "\n```"))
        self.assertFalse(geo.evaluate("{}")["unguarded"]["complete"])
        self.assertFalse(geo.evaluate(json.dumps(self.source))["unguarded"]["complete"])
