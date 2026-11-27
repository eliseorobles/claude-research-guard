"""Regression checks for accepting only representation-preserving Grafana edits."""

import copy
import json
import os
from pathlib import Path
from decimal import Decimal
from unittest.mock import patch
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

    def test_recover_orders_accepted_bodies_and_drops_only_split_bookkeeping(self):
        base = json.loads(self.files["base.json"])
        base["panel_order"] = [2, 7, 1]
        self.files["base.json"] = json.dumps(base)
        # The split has different within-type ordering and uses both group shapes.
        recovered_text = dashboard.recover_merged(self.snapshot, self.files)
        recovered = json.loads(recovered_text)
        self.assertEqual(recovered, self.original)
        self.assertEqual([p["id"] for p in recovered["panels"]], [2, 7, 1])
        self.assertEqual(recovered["panels"][1]["targets"], [{"refId": "A", "expr": "read(7)"}])
        self.assertNotIn("panel_order", recovered)
        self.assertEqual(dashboard.check_merged(self.snapshot, recovered_text), [])
        # An actual metadata field named panel_order must survive recovery.
        original = {**self.original, "panel_order": ["user-defined metadata"]}
        base["panel_order"] = original["panel_order"]
        self.files["base.json"] = json.dumps(base)
        baseline = dashboard.make_baseline(json.dumps(original), group_types=["table"])
        self.assertEqual(json.loads(dashboard.recover_merged(baseline, self.files)), original)

    def test_recovery_preserves_precise_numbers_json_types_and_unicode(self):
        numeric = "123456789012345678901234567890.12345678901234567890123456789"
        threshold = "1.000000000000000000000000000000000001E-95"
        raw_panel = '{"id":9007199254740993,"type":"stat","title":"流量","value":' + numeric + '}'
        metadata = '{"ok":false,"string":"42","null":null,"threshold":' + threshold + '}'
        source = '{"labels":' + metadata + ',"panels":[' + raw_panel + ']}'
        baseline = dashboard.make_baseline(source)
        split = {"base.json": '{"labels":' + metadata + '}', "stat_panels.json": '[' + raw_panel + ']'}
        rendered = dashboard.recover_merged(baseline, split)
        decoded = json.loads(rendered, parse_float=Decimal)
        self.assertEqual(decoded["labels"]["threshold"], Decimal(threshold))
        self.assertIs(decoded["labels"]["ok"], False)
        self.assertEqual(decoded["labels"]["string"], "42")
        self.assertIsNone(decoded["labels"]["null"])
        self.assertEqual(decoded["panels"][0]["id"], 9007199254740993)
        self.assertEqual(decoded["panels"][0]["value"], Decimal(numeric))
        self.assertIn("流量", rendered)
        self.assertIn('\n  "labels"', rendered)
        self.assertEqual(dashboard.check_merged(baseline, rendered), [])
        escaped = r'{"label":"\ud800","panels":[]}'
        surrogate_baseline = dashboard.make_baseline(escaped)
        text = dashboard.recover_merged(surrogate_baseline, {"base.json": escaped})
        self.assertEqual(json.loads(text.encode("utf-8")), json.loads(escaped))

    def test_recovery_refuses_splits_and_revalidates_the_merged_result(self):
        missing = dict(self.files)
        del missing["table_panels.json"]
        duplicates = json.dumps([self.original["panels"][0], self.original["panels"][0]])
        cases = (missing, {**self.files, "extra": "{}"}, {**self.files, "base.json": "{}"},
                 {**self.files, "stat_panels.json": duplicates}, {**self.files, "stat_panels.json": "["})
        for files in cases:
            with self.subTest(files=tuple(files)), self.assertRaises(ValueError):
                dashboard.recover_merged(self.snapshot, files)
        with patch.object(dashboard, "render_json", return_value='{"panels":[]}'):
            with self.assertRaisesRegex(ValueError, "failed its merge check"):
                dashboard.recover_merged(self.snapshot, self.files)

    def test_cli_recover_only_publishes_valid_new_files(self):
        def recover(path):
            return subprocess.run([sys.executable, str(SCRIPTS / "dashboard.py"), "recover", str(baseline),
                                   str(parts), str(path)], capture_output=True, text=True)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            baseline = folder / "baseline.json"
            # No original dashboard file is present in this workspace.
            dashboard.save_baseline(baseline, self.snapshot)
            parts = folder / "split"
            parts.mkdir()
            for name, value in self.files.items():
                (parts / name).write_text(value)
            output = folder / "recovered.json"
            self.assertEqual(recover(output).returncode, 0)
            self.assertEqual(json.loads(output.read_bytes()), self.original)
            output.write_text("keep the existing file")
            self.assertEqual(recover(output).returncode, 1)
            self.assertEqual(output.read_text(), "keep the existing file")
            self.assertEqual(recover(parts / "merged.json").returncode, 1)
            self.assertFalse((parts / "merged.json").exists())
            (parts / "stat_panels.json").write_text("[]")
            fresh = folder / "invalid.json"
            before = set(folder.iterdir())
            self.assertEqual(recover(fresh).returncode, 1)
            self.assertEqual(set(folder.iterdir()), before)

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
