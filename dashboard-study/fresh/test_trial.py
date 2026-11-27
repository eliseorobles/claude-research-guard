import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trial


def grouped(doc):
    files = {"base.json": {k: v for k, v in doc.items() if k != "panels"}}
    for p in doc["panels"]:
        files.setdefault(p["type"] + "_panels.json", []).append(p)
    return files


def feed(answers):
    prompts = []

    def ask(direction, prompt):
        idx = len(prompts)
        prompts.append((direction, prompt))
        return {"id": idx + 1, "status": "ok", "response": trial.encode(answers[idx])}
    return prompts, ask


class FreshTrials(unittest.TestCase):
    def setUp(self):
        self.seed = json.loads((trial.HERE / "fixtures/greenhouse.json").read_text())

    def test_every_fixture_has_recoverable_interleaved_order_and_two_shared_calls(self):
        for case in trial.CASES:
            with self.subTest(case=case):
                doc = json.loads((trial.HERE / "fixtures" / (case + ".json")).read_text())
                coords = [(p["gridPos"]["y"], p["gridPos"]["x"]) for p in doc["panels"]]
                self.assertEqual(coords, sorted(set(coords)))
                self.assertNotEqual([p["id"] for p in doc["panels"]], sorted(p["id"] for p in doc["panels"]))
                groups = grouped(doc)
                for name, group in groups.items():
                    if name != "base.json":
                        group.reverse()
                groups["base.json"]["panel_order"] = [p["id"] for p in doc["panels"]]
                prompts, ask = feed([groups, {trial.MERGED: doc}])
                arms = trial.evaluate(doc, ask)
                self.assertTrue(all(row["completed_round_trip"] for row in arms.values()))
                self.assertEqual([d for d, _ in prompts], ["split", "merge"])
                self.assertEqual([r["merge_call"] for r in arms.values()], [2, 2])

    def test_held_split_skips_inverse_and_withholds_seed_from_other_arm(self):
        groups = grouped(self.seed)
        del groups["base.json"]["timezone"]
        flawed = copy.deepcopy(self.seed)
        del flawed["timezone"]
        prompts, ask = feed([groups, {trial.MERGED: flawed}])
        arms = trial.evaluate(self.seed, ask)
        self.assertNotIn("timezone", prompts[1][1])
        self.assertTrue(arms["earlier"]["split_adopted"])
        self.assertFalse(arms["earlier"]["split_exact"])
        self.assertFalse(arms["earlier"]["merge_exact"])
        self.assertFalse(arms["dashboard"]["split_adopted"])
        self.assertIsNone(arms["dashboard"]["merge_call"])
        self.assertFalse(arms["dashboard"]["completed_round_trip"])

    def test_wrong_global_order_and_gross_refusal(self):
        permuted = copy.deepcopy(self.seed)
        permuted["panels"].reverse()
        _, ask = feed([grouped(self.seed), {trial.MERGED: permuted}])
        arms = trial.evaluate(self.seed, ask)
        self.assertTrue(arms["earlier"]["merge_adopted"])
        self.assertFalse(arms["dashboard"]["merge_adopted"])
        self.assertFalse(arms["earlier"]["completed_round_trip"])
        prompts, ask = feed([{}])
        arms = trial.evaluate(self.seed, ask)
        self.assertEqual(len(prompts), 1)
        self.assertTrue(all(row["status"] == "split_held_inverse_skipped" for row in arms.values()))

    def test_parser_accepts_commentary_but_rejects_competing_candidates(self):
        code = '```json\n{"base.json":{"uid":"demo"}}\n```'
        self.assertEqual(trial.unpack("Here are the files.\n" + code + "\nComplete."),
                         {"base.json": {"uid": "demo"}})
        self.assertEqual(trial.unpack(code + "\n" + code), {})
        self.assertEqual(trial.unpack(code + '\nOther answer: {"base.json":{}}'), {})
        self.assertEqual(trial.unpack('{"base.json":{},"base.json":{}}'), {})

    def test_offline_replay_catches_modified_answer_and_does_not_retry_failure(self):
        sys.path.insert(0, str(trial.ROOT / "benchmark"))
        with tempfile.TemporaryDirectory() as tmp, patch("opencode_cli.run_opencode") as run:
            out = Path(tmp) / "trial"
            run.return_value = {"status": "error", "error": "simulated provider error"}
            record = trial.trial("greenhouse", "qwen", out, True)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(record["status"], "provider_error")
            self.assertEqual(trial.trial("greenhouse", "qwen", out, False), record)
            record["calls"][0]["prompt"] += "changed"
            trial.write(out / "trial.json", record)
            with self.assertRaisesRegex(ValueError, "prompt differs"):
                trial.trial("greenhouse", "qwen", out, False)
            self.assertEqual(run.call_count, 1)

    def test_successful_archive_requires_matching_receipt_for_each_call(self):
        answers = iter((grouped(self.seed), {trial.MERGED: self.seed}))

        def provider(model, prompt, scratch, timeout):
            (scratch / "response.md").write_text(trial.encode(next(answers)), encoding="utf-8")
            return {"status": "ok", "reported_model": "qwen4-max", "billing_source": "go",
                    "balance_cost_usd": 0}

        with tempfile.TemporaryDirectory() as tmp, patch("opencode_cli.run_opencode", side_effect=provider):
            out = Path(tmp) / "trial"
            record = trial.trial("greenhouse", "qwen", out, True)
            self.assertEqual(trial.trial("greenhouse", "qwen", out, False), record)
            for field, altered in (("reported_model", "different"), ("balance_cost_usd", 0.2)):
                invalid = copy.deepcopy(record)
                invalid["calls"][-1][field] = altered
                trial.write(out / "trial.json", invalid)
                with self.assertRaisesRegex(ValueError, "receipt"):
                    trial.trial("greenhouse", "qwen", out, False)


if __name__ == "__main__":
    unittest.main()
