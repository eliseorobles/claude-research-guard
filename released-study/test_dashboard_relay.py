"""Exercise a new run, legacy replay, and a rejected forward transition offline."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("dashboard_relay", Path(__file__).with_name("relay.py"))
relay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(relay)


FILENAME = relay.DASHBOARD_FILE
PANELS = [{"id": 1, "type": "stat"}, {"id": 2, "type": "table"}, {"id": 3, "type": "stat"}]
SOURCE = {"uid": "example", "templating": {"list": []}, "panels": PANELS}
SPLIT_FILES = ["base.json", "stat_panels.json", "timeseries_panels.json", "table_panels.json"]


def sample():
    return {"sample_id": "json1", "sample_type": "json", "metadata": {"start_state": "basic_state"},
            "states": [{"state_id": "basic_state", "solution_folder": "basic", "context": [FILENAME],
                        "prompts": [{"target_state": "panel_type_split", "prompt": "Split dashboard."}]},
                       {"state_id": "panel_type_split", "context": SPLIT_FILES,
                        "prompts": [{"target_state": "basic_state", "prompt": "Merge dashboard."}]}],
            "files": {"basic/" + FILENAME: json.dumps(SOURCE)}}


def mock_editor(bad_split=False):
    def edit(provider, model, prompt, folder, timeout):
        if "Split dashboard." in prompt:
            base = {"uid": "example", "templating": {"list": ["changed"] if bad_split else []}}
            proposal = {"base.json": base, "stat_panels.json": [PANELS[0], PANELS[2]],
                        "timeseries_panels.json": [], "table_panels.json": [PANELS[1]]}
        else:
            proposal = {FILENAME: {**SOURCE, "panels": [PANELS[1], PANELS[0], PANELS[2]]}}
        reply = "".join(f"```{name}\n{json.dumps(value)}\n```\n" for name, value in proposal.items())
        (folder / "response.md").write_text(reply)
        return {"status": "ok", "duration_seconds": 0}
    return edit


class DashboardRelayTests(unittest.TestCase):
    def test_default_recovers_rejected_merge_and_replays_older_policies(self):
        with tempfile.TemporaryDirectory() as tmp:
            for mode in (None, relay.LOSSLESS_DASHBOARD, relay.LEGACY_DASHBOARD):
                out = Path(tmp) / (mode or "default")
                metrics = relay.run(sample(), out, "test", "test", rounds=1, editor=mock_editor(),
                                    dashboard_guard=mode)
                rows = relay.read(out / "turns.json")
                row = next(r for r in rows if r["direction"] == "backward" and r["policy"] == "guarded")
                self.assertEqual(row["adopted"], mode == relay.LEGACY_DASHBOARD)
                if mode is None:
                    self.assertIn("panel_order_changed", row["reasons"])
                    self.assertTrue(row["locally_recovered"])
                    self.assertNotEqual(json.loads(row["candidate"][FILENAME]), SOURCE)
                    self.assertEqual(json.loads(row["retained"][FILENAME]), SOURCE)
                    self.assertEqual(metrics["request_attempts"], 2)
                    self.assertEqual(metrics["policies"]["guarded"]["local_recoveries"], 1)
                if mode == relay.LOSSLESS_DASHBOARD:
                    self.assertEqual(set(row["retained"]), set(SPLIT_FILES))
                self.assertEqual(relay.run(sample(), out, "test", "test", rounds=1, mode="replay"), metrics)

    def test_held_split_does_not_send_original_dashboard_to_inverse_editor(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            metrics = relay.run(sample(), out, "test", "test", rounds=1, editor=mock_editor(True))
            self.assertEqual(metrics["request_attempts"], 2)
            rows = [r for r in relay.read(out / "turns.json") if r["policy"] == "guarded"]
            self.assertEqual([r["adopted"] for r in rows], [False, False])
            self.assertIsNone(rows[1]["call"])
            self.assertFalse(rows[1]["locally_recovered"])
            self.assertEqual(rows[1]["reasons"], ["awaiting_dashboard_correction"])
            self.assertEqual(json.loads(rows[1]["retained"][FILENAME]), SOURCE)
