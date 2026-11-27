import importlib.util
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("released_relay", HERE / "relay.py")
relay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(relay)


def fixture():
    return {
        "sample_id": "fixture1", "sample_type": "example",
        "metadata": {"start_state": "basic_state"},
        "states": [
            {"state_id": "basic_state", "solution_folder": "basic_state", "context": ["seed.txt"],
             "prompts": [{"prompt": "Split into a named part.", "target_state": "parts"}]},
            {"state_id": "parts", "context": ["part_*.txt"],
             "prompts": [{"prompt": "Merge the complete part.", "target_state": "basic_state"}]},
        ],
        "files": {"basic_state/seed.txt": "original unique seed", "distractor_context/note": "fixed note",
                  "parts/hidden.txt": "sealed intermediate answer"},
    }


def answer(folder, text):
    (folder / "response.md").write_text(text, encoding="utf-8")
    return {"status": "ok", "duration_seconds": 0}


class RelayTest(unittest.TestCase):
    def test_shared_prefix_and_divergent_branches(self):
        def editor(provider, model, prompt, folder, timeout):
            self.assertNotIn("sealed intermediate answer", prompt)
            if "Split into a named part." in prompt:
                return answer(folder, "An explanation.\n```part_a.txt\nproposal\n```\n```note\nrewritten note\n```")
            self.assertIn("fixed note", prompt)
            self.assertNotIn("rewritten note", prompt)
            if "proposal" in prompt:
                self.assertNotIn("original unique seed", prompt)
            return answer(folder, "```seed.txt\nreconstructed\n```\nDone.")

        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "run"
            stats = relay.run(fixture(), out, "test", "fixture", rounds=1, maximum=3, editor=editor)
            self.assertEqual(stats["distinct_successful_calls"], 3)
            public_text = (out / "public.json").read_text()
            for secret in ("original unique seed", "fixed note", "sealed intermediate answer", "part_a.txt", "seed.txt"):
                self.assertNotIn(secret, public_text)
            self.assertEqual(len(relay.read(out / "public.json")["turns"]), 4)
            rows = relay.read(out / "turns.json")
            forward = [r for r in rows if r["direction"] == "forward"]
            self.assertEqual(len({r["call"] for r in forward}), 1)
            guarded = next(r for r in forward if r["policy"] == "guarded")
            self.assertFalse(guarded["adopted"])
            self.assertIn("changed_distractor", guarded["reasons"])
            self.assertEqual(guarded["retained"], {"seed.txt": "original unique seed"})
            self.assertEqual(relay.run(fixture(), out, "test", "fixture", rounds=1, mode="replay"), stats)
            rows[-1]["adopted"] = False
            relay.store(out / "turns.json", rows)
            with self.assertRaisesRegex(ValueError, "disagree"):
                relay.run(fixture(), out, "test", "fixture", rounds=1, mode="replay")

    def test_budget_and_failure_do_not_lose_or_repeat_successful_work(self):
        count = []
        def editor(provider, model, prompt, folder, timeout):
            count.append(prompt)
            if len(count) == 2:
                return {"status": "error", "error": "quota"}
            name = "part_a.txt" if "Split into" in prompt else "seed.txt"
            return answer(folder, f"```{name}\ncontents\n```")
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "run"
            opts = dict(rounds=1, maximum=1, editor=editor)
            with self.assertRaisesRegex(RuntimeError, "call limit"):
                relay.run(fixture(), out, "test", "fixture", **opts)
            self.assertEqual(len(count), 1)
            with self.assertRaisesRegex(RuntimeError, "call limit"):
                relay.run(fixture(), out, "test", "fixture", mode="resume", **opts)
            self.assertEqual(len(count), 1)
            opts["maximum"] = 2
            with self.assertRaisesRegex(RuntimeError, "quota"):
                relay.run(fixture(), out, "test", "fixture", mode="resume", **opts)
            with self.assertRaisesRegex(RuntimeError, "call limit"):
                relay.run(fixture(), out, "test", "fixture", mode="resume", **opts)
            self.assertEqual(len(count), 2)
            opts["maximum"] = 3
            with self.assertRaisesRegex(ValueError, "differs"):
                relay.run(fixture(), out, "test", "different", mode="resume", **opts)
            stats = relay.run(fixture(), out, "test", "fixture", mode="resume", **opts)
            self.assertEqual(stats["request_attempts"], 3)
            self.assertEqual(stats["distinct_successful_calls"], 2)
            self.assertEqual(count[1], count[2])
            self.assertEqual(len(relay.read(out / "turns.json")), 4)

    def test_fence_extraction_required_and_unexpected_filenames(self):
        candidate = relay.parse_context_string("Heading\n```x.json\n{}\n```\nPostscript")
        edit = ("base", "changed", "edit", ["x.json"], "forward")
        self.assertFalse(relay.inspect_candidate("ex", edit, {}, candidate, {})["reasons"])
        extra = relay.inspect_candidate("ex", edit, {}, {**candidate, "extra": "content"}, {})
        self.assertTrue(extra["official_files_complete"])
        self.assertEqual(extra["reasons"], ["unexpected_output"])

    def test_chess_header_rule_uses_pre_turn_context(self):
        name = "am112_vs_rashit49_queens_pawn.pgn"
        before = {name: '[White "Ada"]\n[Result "*"]\n\n1. e4 *'}
        after = {name: '[White "Ada"]\n[Result "*"]\n\n1. e4 { new annotation } *'}
        edit = ("basic_state", "space_state", "change annotation", [name], "forward")
        self.assertEqual(relay.invariant_checks("chess5", edit, before, after), {"pgn_game_headers": True})
        after[name] = after[name].replace("Ada", "different player")
        self.assertEqual(relay.invariant_checks("chess5", edit, before, after), {"pgn_game_headers": False})
        self.assertEqual(relay.invariant_checks("chess5", edit, {}, after), {})

    def test_split_merge_protects_current_uid_but_allows_reorganized_panels(self):
        seedfile = "grafana_k8s_api_server.json"
        edit = ("basic_state", "panel_type_split", "split", ["base.json", "stat_panels.json"], "forward")
        prior = {seedfile: '{"uid":"current-id","panels":[1,2]}'}
        candidate = {"base.json": '{"uid":"current-id"}', "stat_panels.json": '[1,2]'}
        self.assertEqual(relay.invariant_checks("json1", edit, prior, candidate), {"grafana_dashboard_uid": True})
        candidate["base.json"] = '{"uid":"different-id"}'
        self.assertEqual(relay.invariant_checks("json1", edit, prior, candidate), {"grafana_dashboard_uid": False})

    def test_seed_and_sample_order_are_provider_independent(self):
        two = fixture()
        two["states"].append({"state_id": "other", "context": ["out"], "prompts": [{"prompt": "undo", "target_state": "basic_state"}]})
        two["states"][0]["prompts"].append({"prompt": "second", "target_state": "other"})
        steps = relay.schedule(two, 10, 14)
        self.assertEqual(steps, relay.schedule(two, 10, 14))
        self.assertEqual(len(steps), 20)
        self.assertEqual({steps[0][1], steps[2][1]}, {"other", "parts"})


if __name__ == "__main__":
    unittest.main()
