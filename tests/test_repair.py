"""Exercise the user-selected fix flow with local CLI doubles and real Git and test processes."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "skills/research-guard/scripts"
sys.path.insert(0, str(SCRIPTS))
import repair
if __package__:
    from .test_providers import WRITE_SESSION
else:
    from test_providers import WRITE_SESSION

HELPER = '''
import json, os, sys
from pathlib import Path
args, packet = sys.argv[1:], sys.stdin.read()
'''
ANSWER = '''
with open(os.environ["CALLS"], "a") as log:
    print(Path(sys.argv[0]).name, file=log)
answer = os.environ["ANSWER"]
'''
AGY = '''
model, agent = args[args.index("--model") + 1], args[args.index("--agent") + 1]
print(json.dumps({"event":"init","init":{"model":model,"agent":agent,"permission_mode":"strict"}}))
print(json.dumps({"event":"result","result":{"status":"SUCCESS","response":answer}}))
'''


class RepairTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name).resolve()
        self.root, self.home = self.work / "repo", self.work / "home"
        self.root.mkdir()
        self.calls = self.work / "calls"
        self.source = self.root / "train.py"
        self.source.write_bytes(b"n = 1\r\n")
        self.caught("from train import n; self.assertEqual(n, 2)")
        (self.root / "saved.py").write_text("from train import n\nassert n > 0\n")
        self.git("init", "-q")
        self.git("add", ".")
        self.env = {**os.environ, "RESEARCH_GUARD_HOME": str(self.home), "CODEX_HOME": str(self.work / "codex-home"),
                    "CALLS": str(self.calls), "PATH": str(self.work) + os.pathsep + os.environ["PATH"]}
        for name, script in (("agy", ANSWER + AGY), ("codex", WRITE_SESSION + ANSWER + "session()\nfinal(answer)")):
            binary = self.work / name
            binary.write_text(f"#!{sys.executable}\n" + HELPER + script)
            binary.chmod(0o755)
        self.flags = ["--file", "train.py", "--problem", "The batch is too small.", "--launch", "--provider", "agy"]
        self.test = ["--test", "python3 -m unittest caught"]
        self.answer()

    def caught(self, assertion):
        (self.root / "caught.py").write_text(
            "import unittest\nclass Train(unittest.TestCase):\n    def test_training(self):\n        " + assertion + "\n")

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root)

    def answer(self, name="train.py", replacement="n = 2"):
        self.env["ANSWER"] = json.dumps({"summary": "Use two examples.", "edits": [
            {"file": name, "old": "n = 1", "new": replacement}]})

    def fix(self, *args, expected=0):
        done = subprocess.run([sys.executable, SCRIPTS / "guard.py", "fix", *args], env=self.env, cwd=self.root,
                              capture_output=True, input="", text=True, timeout=12)
        self.assertEqual(done.returncode, expected, done.stderr + done.stdout)
        return done.stdout + done.stderr

    def test_codex_applies_only_after_original_and_saved_checks(self):
        self.fix("--save-check", "python3 saved.py", "--save-check", self.test[1])
        self.assertIn("python3 saved.py", self.fix("--show"))
        self.assertFalse(self.calls.exists())
        self.flags[-1] = "codex"
        shown = self.fix(*self.flags, *self.test, "--context", "caught.py")
        self.assertEqual(self.calls.read_text(), "codex\n")
        self.assertIn("Your checks passed", shown)
        self.assertEqual(self.source.read_bytes(), b"n = 2\r\n")
        self.assertEqual(self.git("show", ":train.py"), b"n = 1\r\n")
        record, = self.home.rglob("result.json")
        result = json.loads(record.read_text())
        self.assertEqual((result["status"], len(result["checks"])), ("applied", 3))
        self.assertIn("AssertionError", (record.parent / "before.log").read_text())
        self.assertNotIn("saved.py", (record.parent / "prompt.txt").read_text())
        self.assertIn("caught.py", (record.parent / "prompt.txt").read_text())
        self.assertEqual(result["patch_sha256"], hashlib.sha256((record.parent / "fix.patch").read_bytes()).hexdigest())

    def test_agy_applies_a_fix_to_a_file_with_spaces_and_no_final_newline(self):
        self.source.rename(self.root / "my file.py")
        (self.root / "my file.py").write_text("n = 1")
        self.flags[1] = "my file.py"
        self.answer("my file.py")
        self.caught("from pathlib import Path; self.assertEqual(Path('my file.py').read_text(), 'n = 2')")
        self.fix(*self.flags, *self.test)
        self.assertEqual(self.calls.read_text(), "agy\n")
        self.assertEqual((self.root / "my file.py").read_bytes(), b"n = 2")

    def test_failures_leave_sources_and_index_alone(self):
        for test, saved in (("self.fail()", "pass"), ("from train import n; self.assertEqual(n, 2)", "raise SystemExit(2)")):
            self.caught(test)
            (self.root / "saved.py").write_text(saved)
            self.fix("--save-check", "python3 saved.py")
            shown = self.fix(*self.flags, *self.test, expected=1)
            self.assertIn("Check failed", shown)
            self.assertEqual(self.source.read_bytes(), b"n = 1\r\n")
        self.assertEqual(self.calls.read_text(), "agy\nagy\n")

    def test_no_test_means_show_patch_even_with_saved_checks(self):
        self.fix("--save-check", "python3 saved.py")
        shown = self.fix(*self.flags)
        self.assertIn("Nothing was applied", shown)
        self.assertIn("+n = 2", shown)
        self.assertEqual(self.source.read_bytes(), b"n = 1\r\n")
        self.assertFalse(list(self.home.rglob("check-*.log")))

    def test_an_unrelated_passing_check_does_not_authorize_a_fix(self):
        self.caught("self.assertTrue(True)")
        shown = self.fix(*self.flags, *self.test)
        self.assertIn("test already passes", shown)
        self.assertIn("Nothing was applied", shown)
        self.assertEqual(self.source.read_bytes(), b"n = 1\r\n")

    def test_unknown_runner_previews_without_executing_it(self):
        shown = self.fix(*self.flags, "--test", "python3 saved.py")
        self.assertIn("can't verify individual tests", shown)
        self.assertIn("Nothing was applied", shown)
        self.assertFalse(list(self.home.rglob("before.log")))
        self.assertEqual(self.source.read_bytes(), b"n = 1\r\n")

    def test_disappearing_failure_previews_even_if_another_test_passes(self):
        (self.root / "caught.py").write_text(
            "from train import n\nimport unittest\nclass Train(unittest.TestCase):\n"
            "    def test_other(self): pass\n"
            "    @unittest.skipIf(n == 2, 'disabled')\n"
            "    def test_training(self): self.assertEqual(n, 2)\n")
        shown = self.fix(*self.flags, *self.test)
        self.assertIn("same tests", shown)
        self.assertIn("Nothing was applied", shown)
        record, = self.home.rglob("result.json")
        self.assertEqual(json.loads(record.read_text())["status"], "preview")
        self.assertEqual(self.source.read_bytes(), b"n = 1\r\n")

    def test_a_helper_cannot_grade_itself_by_rewriting_the_test(self):
        self.assertTrue(repair.test_file("caught.py", [["python3", "-m", "unittest", "caught.Train"]]))
        self.assertTrue(repair.test_file("caught.py", [["pytest", "./caught.py::Train"]]))
        (self.root / "test.py").write_text("n = 1\n")
        self.answer("test.py")
        shown = self.fix("--file", "test.py", *self.flags[2:], *self.test)
        self.assertIn("separate review", shown)
        self.assertEqual((self.root / "test.py").read_text(), "n = 1\n")
        self.assertFalse(list(self.home.rglob("before.log")))

    def test_warning_uses_original_test_fingerprint_and_never_executes_hook_text(self):
        data = {"cwd": str(self.root), "session_id": "example", "tool_name": "Bash",
                "tool_input": {"command": "python3 -m unittest test_original"},
                "hook_event_name": "PostToolUseFailure", "error": "test failed"}
        for n in range(3):
            output = subprocess.check_output([sys.executable, SCRIPTS / "hook.py", "tool-result"], env=self.env,
                                             cwd=self.root, input=json.dumps(dict(data, tool_use_id=str(n))).encode())
        self.assertIn(b"three times", output)
        self.assertIn("three times", self.fix("--show"))
        self.assertFalse(self.calls.exists())
        shown = self.fix("--file", "train.py", "--launch", "--provider", "agy", *self.test)
        self.assertIn("differs from the one that failed", shown)
        self.assertFalse(list(self.home.rglob("check-*.log")))
        self.assertEqual(self.source.read_bytes(), b"n = 1\r\n")
        (self.root / "test_original.py").write_text(
            "import unittest, train\nclass Fix(unittest.TestCase):\n def test_n(self): self.assertEqual(train.n, 2)\n")
        self.fix("--file", "train.py", "--launch", "--provider", "agy", "--test", "python3 -m unittest test_original")
        self.assertEqual(self.source.read_bytes(), b"n = 2\r\n")

    def test_no_implicit_launch_path_escape_or_secret_dispatch(self):
        self.assertIn("Nothing sent", self.fix(*self.flags[:4], *self.test))
        self.assertIn("The batch is too small", self.fix(*self.flags[:4], "--prepare-only"))
        self.fix(*self.flags[:-2], expected=1)
        (self.root / "link").symlink_to(self.root)
        (self.root / ".env").write_text("x")
        (self.root / "config.py").write_text("password = 'secret12345'")
        for file in ("../home", ".env", ".git/config", "link/train.py", "config.py"):
            self.fix("--file", file, *self.flags[2:], expected=1)
        self.assertFalse(self.calls.exists())

    def test_the_request_and_saved_checks_must_match_the_preview(self):
        shown = self.fix(*self.flags[:4], *self.test, "--prepare-only")
        fingerprint = shown.split("Request ID: ")[1].splitlines()[0]
        args = [*self.flags, *self.test, "--expect", fingerprint]
        self.source.write_text("n = 3\n")
        self.assertIn("changed since", self.fix(*args, expected=1))
        self.source.write_bytes(b"n = 1\r\n")
        self.fix("--save-check", "python3 saved.py")
        self.assertIn("changed since", self.fix(*args, expected=1))
        self.assertFalse(self.calls.exists())
        shown = self.fix(*self.flags[:4], *self.test, "--prepare-only")
        args[-1] = shown.split("Request ID: ")[1].splitlines()[0]
        self.assertIn("Applied", self.fix(*args))
        self.assertEqual(self.calls.read_text(), "agy\n")

    def test_a_user_can_cancel_or_pick_a_helper_in_the_terminal(self):
        for choice, expected in (([""], None), (["1"], "codex"), (["2"], "agy")):
            with self.subTest(choice=choice), patch("sys.stdin.isatty", return_value=True), \
                    patch("builtins.input", side_effect=choice), patch("repair.launch", return_value=0) as launch, \
                    patch("hook.locate", return_value=(self.root, True, self.home)), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(repair.main([*self.flags[:4], "--context", "caught.py", "--goal", "Learn", *self.test]), 0)
                self.assertIn("The batch is too small.", out.getvalue())
                if expected:
                    self.assertEqual(launch.call_args.args[0].provider, expected)
                else:
                    launch.assert_not_called()

    def test_malformed_helper_response_and_bad_edits_do_not_retry_or_apply(self):
        self.env["ANSWER"] = "I checked everything!"
        self.fix(*self.flags, *self.test, expected=1)
        self.answer("caught.py")
        self.fix(*self.flags, *self.test, "--context", "caught.py", expected=1)
        self.answer(replacement="n = (")
        self.fix(*self.flags, *self.test, expected=1)
        self.assertEqual(self.calls.read_text().splitlines(), ["agy"] * 3)
        self.assertFalse(list(self.home.rglob("check-*.log")))
        self.assertEqual(self.source.read_bytes(), b"n = 1\r\n")

    def test_stale_sources_cannot_be_overwritten_and_edits_must_be_unique(self):
        old, new = {"train.py": "n = 1\r\n"}, {"train.py": "n = 2\r\n"}
        self.source.write_text("user work\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            repair.apply_checked(self.root, old, new, repair.diff(old, new))
        self.assertEqual(self.source.read_text(), "user work\n")
        with self.assertRaisesRegex(ValueError, "one exact change"):
            repair.candidate(self.env["ANSWER"], {"train.py": old["train.py"] * 2})
        edits = json.loads(self.env["ANSWER"])
        edits["edits"] *= 2
        with self.assertRaisesRegex(ValueError, "overlap"):
            repair.candidate(json.dumps(edits), old)


if __name__ == "__main__":
    unittest.main()
