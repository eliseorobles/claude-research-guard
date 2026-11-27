import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import relay
from controls import run_controls
from report import embedded_object


class RelayTests(unittest.TestCase):
    def setUp(self):
        self.seed = json.loads((relay.HERE / "manifest.json").read_text())

    def test_score_sensitive_to_order_type_loss_and_addition(self):
        self.assertEqual(relay.similarity({"a":1},{"a":1.0}), 1)
        self.assertLess(relay.similarity({"a":0},{"a":False}), 1)
        self.assertLess(relay.similarity({"a":[1,2]},{"a":[2,1]}), 1)
        self.assertLess(relay.similarity(self.seed, {}), 1)
        self.assertLess(relay.similarity(self.seed, {**self.seed,"extra":[]}), 1)
        self.assertEqual(relay.similarity(self.seed, self.seed), 1)

    def test_every_forward_task_changes_seed_and_inverse_restores_it(self):
        for task in relay.TASKS:
            with self.subTest(task=task):
                field, forward = relay.expected(self.seed, task, False)
                self.assertNotEqual(forward, self.seed[field])
                self.assertEqual(relay.expected(self.seed, task, True), (field, self.seed[field]))
                self.assertFalse(relay.evaluate(relay.compact(self.seed), self.seed, (field, forward))["target_matches_oracle"])
        orders = relay.schedule()
        self.assertEqual(len(orders), 20)
        for begin in (0, 10):
            self.assertEqual({name for name, _ in orders[begin:begin+10]}, set(relay.TASKS))
        for i in range(0, 20, 2):
            self.assertEqual(orders[i + 1], (orders[i][0], True))

    def test_format_sensitivity_on_a_single_embedded_answer(self):
        document = '{"batch": 3}'
        answer = "```json\n" + document + "\n```\nThe edit is complete."
        self.assertEqual(embedded_object(answer), {"batch": 3})
        self.assertEqual(relay.evaluate(relay.state_text(answer), {}, ("batch", 3))["seed_similarity"], 0)
        self.assertIsNone(embedded_object(answer + "\n" + answer))
        self.assertIsNone(embedded_object('{"batch": 3} {"batch": 4}'))

    def test_contract_controls(self):
        self.assertEqual(len(run_controls()), 10)

    def test_branch_on_protected_damage_and_replay(self):
        def emit(provider, model, prompt):
            current = json.loads(prompt.split("Current document, manifest.json:\n")[1])
            current["contracts"]["cache"]["max_reencodes"] = 5
            return {"prompt":prompt, "response":json.dumps(current), "model":model}
        with tempfile.TemporaryDirectory() as temp, patch.object(relay, "do_call", side_effect=emit):
            out = Path(temp) / "trial"
            with patch("builtins.print"):
                stats = relay.replay_or_run(out, "fixture", "controlled")
                self.assertEqual(stats, relay.replay_or_run(out))
            self.assertEqual(stats["guarded"]["exact_round_trips"], 10)
            self.assertEqual(stats["guarded"]["adopted_turns"], 0)
            self.assertEqual(stats["guarded"]["forward_targets_met"], 0)
            self.assertLess(stats["unguarded"]["rs_at_turn"]["20"], 1)
            trace = json.loads((out / "transcript.json").read_text())
            self.assertEqual(len(trace["calls"]), 39)
            trace["calls"][1]["prompt"] += "tampered"
            relay.write_json(out / "transcript.json", trace)
            with self.assertRaisesRegex(ValueError, "prompt mismatch"):
                relay.replay_or_run(out)


if __name__ == "__main__":
    unittest.main()
