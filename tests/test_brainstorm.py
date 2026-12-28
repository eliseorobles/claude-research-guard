"""Exercise the brainstorm CLI and its saved runs without a subscription or network."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/research-guard/scripts"))
import guard
import opencode_go


class BrainstormTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.runs = self.root / "runs"
        self.store = self.root / "opencode/auth.json"
        self.store.parent.mkdir()
        self.store.write_text(json.dumps({"opencode-go": {"type": "api", "key": "fixture-go-key"}}))
        stack.enter_context(patch.dict(os.environ, {"XDG_DATA_HOME": str(self.root)}))
        stack.callback(os.chdir, Path.cwd())
        stack.callback(os.umask, os.umask(0o077))
        stack.callback(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))
        os.chdir(self.root)
        stack.enter_context(patch("socket.create_connection", side_effect=AssertionError("unexpected network")))
        stack.enter_context(patch.object(guard, "run_provider", side_effect=AssertionError("unexpected fallback")))
        self.request = stack.enter_context(patch.object(opencode_go, "request", side_effect=self.reply))
        self.settings = {"useBalance": False}
        self.answer = "Compare three held-out splits. Stop if recall falls."
        self.receipt = {
            "model": "deepseek-v4.1-flash",
            "usage": {"cost": 0, "opencode": {"billing_source": "go"}},
            "choices": [{"finish_reason": "stop", "message": {"content": self.answer}}],
        }
        self.payloads = []

    def reply(self, method, path, key, deadline, payload=None, session=None):
        if path == "/console/api/go/status":
            return json.dumps(self.settings).encode()
        if path == "/inference/go/v1/usage":
            return json.dumps({"usage": {p: {"status": "ok"} for p in ("rolling", "weekly", "monthly")}}).encode()
        self.assertEqual((method, path), ("POST", "/inference/go/openai/v1/chat/completions"))
        self.payloads.append(payload)
        return json.dumps(self.receipt).encode()

    def brainstorm(self, *args, expected=0):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            try:
                code = guard.main(["brainstorm", *map(str, args), "--runs-dir", str(self.runs)])
            except SystemExit as stopped:
                code = stopped.code
        shown = out.getvalue() + err.getvalue()
        self.assertEqual(code, expected, shown)
        self.assertNotIn("fixture-go-key", shown)
        return shown

    def only_run(self):
        folder, = self.runs.iterdir()
        return folder

    def test_one_explicit_question_routes_only_to_flash_and_verifies_offline(self):
        Path("CLAUDE.md").write_text("Private instructions")
        Path("train.py").write_text("Private model")
        topic = "How can we improve recall on rare classes?"
        self.assertIn(self.answer, self.brainstorm(topic))
        body, = self.payloads
        self.assertEqual(body["model"], "deepseek-v4.1-flash")
        self.assertNotIn("tools", body)
        folder = self.only_run()
        prompt = (folder / "prompt.txt").read_text()
        self.assertEqual(body["messages"], [{"role": "user", "content": prompt}])
        self.assertIn(topic, prompt)
        self.assertNotIn("Private instructions", prompt)
        self.assertNotIn("Private model", prompt)
        manifest = json.loads((folder / "manifest.json").read_text())
        self.assertEqual((manifest["mode"], manifest["status"]), ("brainstorm", "ok"))
        self.assertEqual(set(manifest["providers"]), {"opencode-go"})
        receipt = manifest["providers"]["opencode-go"]
        self.assertEqual(receipt["model"], "opencode-go/deepseek-v4.1-flash")
        self.assertEqual((receipt["billing_source"], receipt["balance_cost_usd"]), ("go", 0))
        self.assertFalse(any(b"fixture-go-key" in p.read_bytes() for p in folder.rglob("*") if p.is_file()))
        self.store.unlink()
        self.request.reset_mock()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(guard.verify(folder), 0)
        self.request.assert_not_called()

    def test_only_the_git_context_previewed_by_the_user_can_be_sent(self):
        repo = self.root / "checkout"
        repo.mkdir()
        os.chdir(repo)

        def git(*args):
            subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=Fixture",
                            "-c", "user.email=test@example.org", *args], capture_output=True, check=True)

        git("init", "-q")
        Path("train.py").write_text("epochs = 5\n")
        git("add", "train.py")
        git("commit", "-qm", "base")
        Path("train.py").write_text("epochs = 7\n")
        Path(".env").write_text("UNRELATED=private-config-marker\n")
        Path("opencode").mkdir()
        Path("opencode/auth.json").write_text('{"opencode-go":{"type":"api","key":"private-go-marker"}}')
        args = ("Compare two schedules.", "--base", "HEAD")
        shown = self.brainstorm(*args, "--prepare-only")
        self.assertIn("train.py", shown)
        request_id = re.search(r"Request ID: ([0-9a-f]{64})", shown)
        self.assertIsNotNone(request_id, shown)
        Path("train.py").write_text("epochs = 9\n")
        self.brainstorm(*args, "--expect", request_id[1], expected=2)
        self.request.assert_not_called()
        Path("train.py").write_text("epochs = 7\n")
        self.brainstorm(*args, "--expect", request_id[1])
        body, = self.payloads
        self.assertIn("epochs = 7", body["messages"][0]["content"])
        self.assertNotIn("private-config-marker", str(body))
        self.assertNotIn("private-go-marker", str(body))

    def test_dash_reads_only_supplied_text_from_stdin(self):
        question = "What can we try in one GPU hour?"
        with io.TextIOWrapper(io.BytesIO(question.encode())) as stream, patch("sys.stdin", stream):
            self.brainstorm("-")
        body, = self.payloads
        self.assertIn(question, body["messages"][0]["content"])

    def test_quick_repo_excerpts_are_screened_budgeted_and_rebuild_the_same_prompt(self):
        repo = self.root / "example"
        repo.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        (repo / "stalls.py").write_text("detect_repeated_warning = True\n" * 1000)
        (repo / "auth.json").write_text('{"key":"sensitive-value"}')
        args = ("Reduce repeated stall warnings", "--repo", repo, "--max-input-bytes", 6000)
        self.brainstorm(*args)
        run = self.only_run()
        prompt = (run / "prompt.txt").read_bytes()
        self.assertLessEqual(len(prompt), 6000)
        self.assertIn(b"stalls.py:", prompt)
        self.assertNotIn(b"sensitive-value", prompt)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(guard.verify(run), 0)

    def test_one_verified_track_of_a_partial_run_can_be_followed_up_with_one_flash_call(self):
        # This fixture only returns Flash receipts, so the Pro track must fail.
        self.brainstorm("What should we test?", "--swarm", expected=1)
        run = self.only_run()
        self.payloads.clear()
        self.brainstorm("How can we measure it?", "--follow-up", run / "02-bottleneck")
        payload, = self.payloads
        self.assertEqual(payload["model"], "deepseek-v4.1-flash")
        self.assertIn(self.answer, payload["messages"][0]["content"])

    def test_explicit_brief_and_evidence_can_be_prepared_without_login(self):
        self.store.unlink()
        Path("question.md").write_text("Compare pooling strategies.")
        Path("notes.txt").write_text("Averages lose detail.")
        self.brainstorm("--brief", "question.md", "--evidence", "notes.txt", "--prepare-only")
        folder = self.only_run()
        prompt = (folder / "prompt.txt").read_text()
        self.assertIn("Compare pooling strategies.", prompt)
        self.assertIn("Averages lose detail.", prompt)
        self.assertNotIn(str(self.root), prompt)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(guard.verify(folder), 0)
        self.request.assert_not_called()

    def test_private_or_ambiguous_inputs_cannot_start_a_handoff(self):
        Path(".env").write_text("private")
        Path("answer.md").write_text("password = 'private123'")
        Path("alias.txt").symlink_to(".env")
        Path("notes.txt").write_text("valid evidence")
        Path("sample").mkdir()
        Path("sample/readme.md").write_text("private source")
        Path("linked").symlink_to("sample", target_is_directory=True)
        for args in (("   ",), ("A", "--brief", "answer.md"), ("A", "--evidence", ".env"),
                     ("A", "--evidence", "alias.txt"), ("A", "--evidence", "answer.md"),
                     ("A", "--evidence", "linked/readme.md"), ("password = 'private123'",),
                     ("A", "--max-input-bytes", "14", "--evidence", "notes.txt")):
            with self.subTest(args=args):
                self.brainstorm(*args, expected=2)
        self.request.assert_not_called()

    def test_extra_usage_and_wrong_billing_do_not_trigger_fallback(self):
        self.settings["useBalance"] = True
        self.brainstorm("Find alternatives", expected=1)
        self.assertFalse(self.payloads)
        self.settings["useBalance"] = False
        self.receipt["usage"]["opencode"]["billing_source"] = "balance"
        self.assertNotIn(self.answer, self.brainstorm("Search", expected=1))
        self.assertEqual(len(self.payloads), 1)
        self.assertFalse(list(self.runs.rglob("response.md")))

    def test_doctor_checks_quota_only_when_requested_and_never_sends_a_prompt(self):
        with contextlib.redirect_stdout(io.StringIO()) as shown:
            self.assertEqual(guard.main(["doctor"]), 0)
            self.request.assert_not_called()
            self.assertEqual(guard.main(["doctor", "--check-go"]), 0)
            self.settings["useBalance"] = True
            self.assertEqual(guard.main(["doctor", "--check-go"]), 1)
        self.assertIn("opencode-go/deepseek-v4.1-flash", shown.getvalue())
        self.assertNotIn("fixture-go-key", shown.getvalue())
        self.assertFalse(self.payloads)
        self.assertFalse(self.runs.exists())

    def test_deepseek_is_opt_in_and_does_not_replace_the_original_reviewers(self):
        Path("question.md").write_text("Study the data split.")
        for mode, providers in (("audit", {"codex", "agy"}), ("review", {"agy"}),
                                ("research", {"codex"}), ("crosscheck", {"codex", "agy"})):
            runs = self.runs / mode
            with self.subTest(mode=mode), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(guard.main([mode, "--brief", "question.md", "--runs-dir", str(runs),
                                             "--prepare-only"]), 0)
                folder, = runs.iterdir()
                manifest = json.loads((folder / "manifest.json").read_text())
                self.assertEqual(set(manifest["providers"]), providers)
        self.request.assert_not_called()

    def test_verify_checks_the_model_billing_and_answer_even_if_hashes_are_replaced(self):
        self.brainstorm("What should we test?")
        folder = self.only_run()
        manifest = folder / "manifest.json"
        original = manifest.read_text()
        output = folder / "opencode-go"
        receipt = json.loads((output / "stdout.json").read_text())
        edited = [
            ("response.md", b"Different answer"),
            ("stdout.json", json.dumps({**receipt, "model": "deepseek-v4.1-flash-fast"}).encode()),
            ("stdout.json", json.dumps({**receipt, "usage": {**receipt["usage"], "cost": 1}}).encode()),
        ]
        for filename, data in edited:
            with self.subTest(data=data):
                path = output / filename
                saved = path.read_bytes()
                path.write_bytes(data)
                doc = json.loads(original)
                doc["providers"]["opencode-go"]["artifacts"][filename] = hashlib.sha256(data).hexdigest()
                manifest.write_text(json.dumps(doc))
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                    guard.verify(folder)
                path.write_bytes(saved)
                manifest.write_text(original)
        for updates in ({"model": "opencode-go/deepseek-v4.1-flash-fast"}, {"billing_source": "balance"},
                        {"balance_cost_usd": False}):
            with self.subTest(updates=updates):
                doc = json.loads(original)
                doc["providers"]["opencode-go"].update(updates)
                manifest.write_text(json.dumps(doc))
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                    guard.verify(folder)

    def test_follow_up_verifies_and_reuses_only_the_previous_question_and_reply(self):
        Path("private.txt").write_text("Do not send this a second time.")
        self.brainstorm("What should we test?", "--evidence", "private.txt")
        first = self.only_run()
        self.brainstorm("Which idea is cheapest?", "--follow-up", first)
        self.assertEqual(len(self.payloads), 2)
        prompt = self.payloads[-1]["messages"][0]["content"]
        for part in ("What should we test?", "Which idea is cheapest?", self.answer):
            self.assertIn(part, prompt)
        self.assertNotIn("Do not send this a second time.", prompt)
        (first / "opencode-go" / "response.md").write_text("New text")
        self.request.reset_mock()
        self.brainstorm("Continue", "--follow-up", first, expected=2)
        self.request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
