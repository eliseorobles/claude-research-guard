"""Regression checks for accepting only representation-preserving Grafana edits."""

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "skills/research-guard/scripts"
sys.path.insert(0, str(SCRIPTS))
import dashboard


def panel(id_, kind, value):
    return {"id": id_, "type": kind, "title": "Reads", "targets": [{"refId": "A", "expr": value}]}


def reason_codes(reasons):
    return {r.partition(":")[0] for r in reasons}


class DashboardTest(unittest.TestCase):
    def setUp(self):
        self.original = {
            "uid": "production", "editable": False, "schemaVersion": 12,
            "__requires": {"panels": ["timeseries", "stat"]}, "tags": ["first", "second"],
            "panels": [panel(2, "stat", "read(2)"), panel(7, "timeseries", "read(7)"),
                       panel(1, "stat", "read(1)")],
        }
        self.source = json.dumps(self.original)
        self.snapshot = dashboard.make_baseline(self.source, group_types=["table"])
        self.files = self.split_files()

    def split_files(self):
        base = {k: v for k, v in self.original.items() if k != "panels"}
        rows = self.original["panels"]
        return {"base.json": json.dumps({**base, "panels": []}),
                "stat_panels.json": json.dumps([rows[2], rows[0]]),
                "timeseries_panels.json": json.dumps({"panels": [rows[1]]}),
                "table_panels.json": "[]"}

    def test_complete_split_and_merge_with_harmless_representation_changes(self):
        self.assertEqual(dashboard.check_split(self.snapshot, self.files), [])
        base = json.loads(self.files["base.json"])
        del base["panels"]
        base["panel_order"] = [2, 7, 1]
        self.files["base.json"] = json.dumps(base)
        self.assertEqual(dashboard.check_split(self.snapshot, self.files), [])
        equivalent = json.dumps(self.original, sort_keys=True, indent=2).replace('"id": 2,', '"id": 2.00,')
        self.assertEqual(dashboard.check_merged(self.snapshot, equivalent), [])
        merged = {**self.original, "panel_order": [2, 7, 1]}
        self.assertIn("metadata_changed", reason_codes(dashboard.check_merged(self.snapshot, json.dumps(merged))))
        base["panel_order"] = [2, 1, 7]
        self.files["base.json"] = json.dumps(base)
        self.assertIn("panel_order_changed", reason_codes(dashboard.check_split(self.snapshot, self.files)))

    def test_nested_settings_and_types(self):
        for value in (["stat", "timeseries"], ["timeseries", "stat", "table"], []):
            candidate = copy.deepcopy(self.original)
            candidate["__requires"]["panels"] = value
            self.assertIn("metadata_changed", reason_codes(dashboard.check_merged(self.snapshot, json.dumps(candidate))))
        for key, value in [("editable", 0), ("schemaVersion", "12"), ("tags", ["second", "first"])]:
            candidate = {**self.original, key: value}
            self.assertIn("metadata_changed", reason_codes(dashboard.check_merged(self.snapshot, json.dumps(candidate))))
        base = json.loads(self.files["base.json"])
        base["__requires"]["panels"].append("table")
        self.files["base.json"] = json.dumps(base)
        self.assertIn("metadata_changed", reason_codes(dashboard.check_split(self.snapshot, self.files)))

    def test_interleaved_global_order_and_full_payload(self):
        changed = copy.deepcopy(self.original)
        changed["panels"] = [changed["panels"][0], changed["panels"][2], changed["panels"][1]]
        self.assertEqual(dashboard.check_merged(self.snapshot, json.dumps(changed)), ["panel_order_changed"])
        changed = copy.deepcopy(self.original)
        changed["panels"][0]["targets"][0]["expr"] = "read(3)"
        self.assertIn("panel_content_changed", reason_codes(dashboard.check_merged(self.snapshot, json.dumps(changed))))
        self.files["stat_panels.json"] = json.dumps([changed["panels"][0], changed["panels"][2]])
        self.assertIn("panel_content_changed", reason_codes(dashboard.check_split(self.snapshot, self.files)))

    def test_panel_id_loss_duplication_and_types(self):
        for replacement, expected in [("2", "panel_ids_changed"), (True, "invalid_candidate"), (7, "invalid_candidate")]:
            with self.subTest(replacement=replacement):
                changed = copy.deepcopy(self.original)
                changed["panels"][0]["id"] = replacement
                self.assertIn(expected, reason_codes(dashboard.check_merged(self.snapshot, json.dumps(changed))))
        changed = copy.deepcopy(self.original)
        changed["panels"].pop()
        self.assertIn("panel_ids_changed", reason_codes(dashboard.check_merged(self.snapshot, json.dumps(changed))))

    def test_empty_groups_wrong_group_and_extra_markup(self):
        files = dict(self.files)
        del files["table_panels.json"]
        self.assertIn("files_changed", reason_codes(dashboard.check_split(self.snapshot, files)))
        files = {**self.files, "misc.json": "{}"}
        self.assertIn("files_changed", reason_codes(dashboard.check_split(self.snapshot, files)))
        files = {**self.files, "table_panels.json": self.files["timeseries_panels.json"], "timeseries_panels.json": "[]"}
        self.assertIn("panel_group_changed", reason_codes(dashboard.check_split(self.snapshot, files)))
        files = {**self.files, "timeseries_panels.json": '{"panels":[], "discarded": 1}'}
        self.assertIn("invalid_candidate", reason_codes(dashboard.check_split(self.snapshot, files)))
        self.assertEqual(dashboard.check_split(dashboard.make_baseline('{"panels":[]}'), {"base.json": "{}"}), [])

    def test_guard_rejects_ambiguous_and_lossy_json(self):
        for invalid in ('{"panels":[],"panels":[]}', '{"panels":[],"threshold":NaN}', '[]', '{}'):
            with self.assertRaises(ValueError):
                dashboard.make_baseline(invalid)
            self.assertIn("invalid_candidate", reason_codes(dashboard.check_merged(self.snapshot, invalid)))
        with self.assertRaisesRegex(ValueError, "duplicate panel ID"):
            dashboard.make_baseline('{"panels":[{"id":1,"type":"stat"},{"id":1.00,"type":"stat"}]}')
        with self.assertRaisesRegex(ValueError, "filename-safe"):
            dashboard.make_baseline('{"panels":[]}', group_types=["../../private"])
        snapshot = dashboard.make_baseline('{"panels":[],"x":0.1234567890123456789012345}')
        self.assertIn("metadata_changed", reason_codes(dashboard.check_merged(snapshot, '{"panels":[],"x":0.1234567890123456789012346}')))
        self.assertNotIn("read(7)", json.dumps(self.snapshot))

    def test_snapshot_exclusive_private_and_fail_closed_cli(self):
        def cli(*args):
            return subprocess.run([sys.executable, str(SCRIPTS / "dashboard.py"), *map(str, args)],
                                  capture_output=True, text=True)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source, baseline = folder / "source.json", folder / "snapshot.json"
            source.write_text(self.source)
            self.assertEqual(cli("snapshot", baseline, source, "--group-type", "table").returncode, 0)
            first = baseline.read_bytes()
            self.assertEqual(cli("snapshot", baseline, source).returncode, 2)
            self.assertEqual(baseline.read_bytes(), first)
            if os.name == "posix":
                self.assertEqual(baseline.stat().st_mode & 0o777, 0o400)
            split_dir = folder / "split"
            split_dir.mkdir()
            for name, value in self.files.items():
                (split_dir / name).write_text(value)
            self.assertEqual(cli("check-split", baseline, split_dir).returncode, 0)
            self.assertEqual(cli("check-merged", baseline, source).returncode, 0)
            (split_dir / "unknown").touch()
            self.assertEqual(cli("check-split", baseline, split_dir).returncode, 1)
            corrupt = json.loads(first)
            corrupt["panels"].reverse()
            bad = folder / "wrong.json"
            bad.write_text(json.dumps(corrupt))
            self.assertEqual(cli("check-merged", bad, source).returncode, 2)
            self.assertEqual(cli("check-merged", folder / "absent.json", source).returncode, 2)


if __name__ == "__main__":
    unittest.main()
