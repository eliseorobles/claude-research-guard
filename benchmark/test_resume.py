import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import relay


class ResumeTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.out = Path(workspace.name) / "interrupted"
        self.path = self.out / "transcript.json"
        for target in (patch.object(relay, "ROUNDS", 2), patch("builtins.print")):
            target.start()
            self.addCleanup(target.stop)

    def answer(self, provider, model, prompt):
        doc = json.loads(prompt.split("Current document, manifest.json:\n")[1])
        # The guard holds its input while the unguarded state changes each turn.
        doc["contracts"]["cache"]["max_reencodes"] += 1
        return {"model": model, "prompt": prompt, "response": json.dumps(doc)}

    def partial(self):
        def interrupt(provider, model, prompt):
            if provider_call.call_count == 3:
                raise RuntimeError("test interruption")
            return self.answer(provider, model, prompt)

        with patch.object(relay, "do_call", side_effect=interrupt) as provider_call:
            with self.assertRaisesRegex(RuntimeError, "test interruption"):
                relay.replay_or_run(self.out, "codex", "fixture")
        return json.loads(self.path.read_text())

    def test_resumes_between_policies_on_a_diverged_turn(self):
        prefix = self.partial()["calls"]
        self.assertEqual(len(prefix), 2)
        with patch.object(relay, "do_call", side_effect=self.answer) as request:
            resumed = relay.replay_or_run(self.out, "codex", "fixture", resume=True)
            self.assertEqual(request.call_count, 5)
            clean = self.out.parent / "clean"
            self.assertEqual(resumed, relay.replay_or_run(clean, "codex", "fixture"))
        saved = json.loads(self.path.read_text())["calls"]
        self.assertEqual(prefix, saved[:2])
        self.assertEqual(saved, json.loads((clean / "transcript.json").read_text())["calls"])
        self.assertEqual(resumed, relay.replay_or_run(self.out))
        with patch.object(relay, "do_call") as request, self.assertRaisesRegex(ValueError, "already has scores"):
            relay.replay_or_run(self.out, "codex", "fixture", resume=True)
        request.assert_not_called()

    def test_rejects_damaged_or_mixed_checkpoints_before_inference(self):
        prefix = self.partial()
        with patch.object(relay, "do_call") as request:
            for provider, model in (("agy", "fixture"), ("codex", "different")):
                with self.subTest(provider=provider, model=model), self.assertRaisesRegex(ValueError, "differs"):
                    relay.replay_or_run(self.out, provider, model, resume=True)
            with patch.object(relay, "DISTRACTOR", "changed fixture"), self.assertRaisesRegex(ValueError, "fixture"):
                relay.replay_or_run(self.out, "codex", "fixture", resume=True)
            with patch.object(relay, "SEED", relay.SEED + 1), self.assertRaisesRegex(ValueError, "seed"):
                relay.replay_or_run(self.out, "codex", "fixture", resume=True)
            with relay.writer_lock(self.out), self.assertRaisesRegex(ValueError, "lock"):
                relay.replay_or_run(self.out, "codex", "fixture", resume=True)
            prefix["calls"][-1]["response"] += "altered"
            relay.write_json(self.path, prefix)
            with self.assertRaisesRegex(ValueError, "checksum"):
                relay.replay_or_run(self.out, "codex", "fixture", resume=True)
            request.assert_not_called()

    def test_legacy_prefix_checks_and_upgrade(self):
        prefix = self.partial()
        del prefix["experiment_sha256"], prefix["checkpoint_sha256"]
        prefix["format"] = 1
        for field, bad in (("prompt", "unrelated packet"), ("model", "wrong-model"), ("response", "")):
            with self.subTest(field=field):
                call = prefix["calls"][-1]
                original = call[field]
                call[field] = bad
                relay.write_json(self.path, prefix)
                with patch.object(relay, "do_call") as request, self.assertRaises(ValueError):
                    relay.replay_or_run(self.out, "codex", "fixture", resume=True)
                request.assert_not_called()
                call[field] = original
        relay.write_json(self.path, prefix)
        with patch.object(relay, "do_call", side_effect=self.answer):
            relay.replay_or_run(self.out, "codex", "fixture", resume=True)
        upgraded = json.loads(self.path.read_text())
        self.assertEqual(upgraded["format"], 2)
        self.assertEqual(upgraded["calls"][:2], prefix["calls"])
        self.assertEqual(upgraded["started_utc"], prefix["started_utc"])

    def test_all_answers_saved_before_scores_require_no_new_request(self):
        real_write = relay.write_json

        def fail_before_scores(path, value):
            if path.name == "scores.json":
                raise OSError("interrupted before scores")
            real_write(path, value)

        with patch.object(relay, "write_json", side_effect=fail_before_scores), \
                patch.object(relay, "do_call", side_effect=self.answer), self.assertRaises(OSError):
            relay.replay_or_run(self.out, "codex", "fixture")
        before = self.path.read_bytes()
        with patch.object(relay, "do_call") as request:
            stats = relay.replay_or_run(self.out, "codex", "fixture", resume=True)
            self.assertEqual(stats, relay.replay_or_run(self.out))
            request.assert_not_called()
        self.assertEqual(before, self.path.read_bytes())


if __name__ == "__main__":
    unittest.main()
