"""Positive controls on six previously successful model splits, entirely offline."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
FRESH = ROOT / "dashboard-study/fresh"
CLI = ROOT / "skills/research-guard/scripts/dashboard.py"
sys.path.insert(0, str(FRESH))
import trial


class ArchivedSplitRecoveryTests(unittest.TestCase):
    def invoke(self, cwd, *args, expected=0):
        result = subprocess.run([sys.executable, "-B", str(CLI), *args], cwd=cwd,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)

    def test_verified_recovery_from_archives_without_reference_fallback(self):
        for case in trial.CASES:
            source = (FRESH / "fixtures" / (case + ".json")).read_bytes()
            for editor in trial.MODELS:
                with self.subTest(case=case, editor=editor), tempfile.TemporaryDirectory() as tmp:
                    with patch.object(trial.opencode_cli, "run_opencode",
                                      side_effect=AssertionError("Replay must run offline")):
                        record = trial.trial(case, editor, FRESH / "results" / editor / case, live=False)
                    self.assertTrue(all(arm["completed_round_trip"] for arm in record["arms"].values()))
                    call = next(c for c in record["calls"] if c["direction"] == "split")
                    split = trial.unpack(call["response"])
                    work = Path(tmp)
                    seed = work / "source.json"
                    seed.write_bytes(source)
                    self.invoke(work, "snapshot", "baseline.json", "source.json")
                    seed.unlink()
                    directory = work / "split"
                    directory.mkdir()
                    for name, value in split.items():
                        (directory / name).write_text(json.dumps(value), encoding="utf-8")
                    self.invoke(work, "recover", "baseline.json", "split", "result.json")
                    # An independent whole-document comparison preserves JSON types and list order.
                    recovered = json.loads((work / "result.json").read_bytes())
                    self.assertEqual(json.dumps(recovered, sort_keys=True),
                                     json.dumps(json.loads(source), sort_keys=True))
                    self.invoke(work, "check-merged", "baseline.json", "result.json")

                    # Real split with one lost setting. Its fingerprint cannot restore the value.
                    base_path = directory / "base.json"
                    base = json.loads(base_path.read_bytes())
                    del base["title"]
                    base_path.write_text(json.dumps(base), encoding="utf-8")
                    self.invoke(work, "recover", "baseline.json", "split", "damaged.json", expected=1)
                    self.assertFalse((work / "damaged.json").exists())


if __name__ == "__main__":
    unittest.main()
