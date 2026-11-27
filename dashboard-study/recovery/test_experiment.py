from pathlib import Path
import json
import unittest
from unittest.mock import patch

import experiment


class RecoveryEvidenceTests(unittest.TestCase):
    def test_exact_numbers_types_and_order(self):
        read, same, canonical = experiment.read_document, experiment.equal, experiment.canonical
        a = read('{"b":[-0,1.0000],"a":0.123456789012345678901}')
        b = read('{"a":123456789012345678901e-21,"b":[0.0,1e0]}')
        self.assertTrue(same(a, b))
        self.assertEqual(canonical(a), canonical(b))
        self.assertFalse(same(read('[1,2]'), read('[2,1]')))
        self.assertFalse(same(read('{"n":true}'), read('{"n":1}')))
        self.assertFalse(same(read('0.123456789012345678901'), read('0.123456789012345678902')))
        for bad in ('{"x":0,"x":1}', 'NaN', 'Infinity'):
            with self.assertRaises(ValueError):
                read(bad)

    def test_repaired_dashboard_uses_only_verified_split_and_baseline_order(self):
        seed = '{"title":"original","panels":[{"id":9,"type":"stat","v":"x"},{"id":1,"type":"table","v":"y"}]}'
        baseline = experiment.dashboard.make_baseline(seed)
        split = {"base.json": '{"title":"original"}',
                 "table_panels.json": '[{"v":"y","type":"table","id":1}]',
                 "stat_panels.json": '[{"v":"x","type":"stat","id":9}]'}
        repaired = experiment.apply_recovery(baseline, split, True)
        self.assertTrue(experiment.equal(experiment.read_document(seed), experiment.read_document(repaired)))
        self.assertNotEqual(seed, repaired)
        with patch.object(experiment.dashboard, "recover_merged", side_effect=AssertionError("unexpected recovery")):
            self.assertIsNone(experiment.apply_recovery(baseline, split, False))
        split["base.json"] = '{"title":"damaged"}'
        with self.assertRaises(ValueError):
            experiment.apply_recovery(baseline, split, True)

    def test_archive_pin_is_required(self):
        pins = json.loads((experiment.HERE / "inputs.json").read_bytes())
        broken = dict(pins["lanes"]["agy"])
        broken["archive_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "archive digest"):
            experiment.archive_inputs("agy", broken)
        broken = json.loads(json.dumps(pins["lanes"]["agy"]))
        broken["turns"][0]["prompt_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "call pin"):
            experiment.archive_inputs("agy", broken)

    def test_all_published_artifacts_replay_offline(self):
        files = experiment.evaluate()
        result = json.loads(files["results.json"])
        self.assertEqual(result["before_exact"], 1)
        self.assertEqual(result["after_exact"], 5)
        self.assertEqual(result["new_model_calls"], 0)
        self.assertEqual(result["treated"], 4)
        self.assertNotIn("recovered/opus.json", files)
        self.assertTrue(all(not lane["after"]["byte_equal"] for lane in result["lanes"]))
        for name, expected in files.items():
            self.assertEqual((experiment.HERE / name).read_bytes(), expected, name)


if __name__ == "__main__":
    unittest.main()
