"""Exercise candidate checks without a provider or changes to a real checkout."""
import fcntl
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/research-guard/scripts"))
import fixchecks


def command(script, *args):
    return [sys.executable, "-c", "import os, sys\nfrom pathlib import Path\n" + script, *args]


class CheckTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name).resolve()
        self.repo = self.folder / "repo"
        self.out = self.repo / ".research-guard" / "checks"
        self.out.mkdir(parents=True)
        self.before = {"pkg/model.py": "x = 1\r\n"}
        self.after = {"pkg/model.py": "x = 2\r\n"}
        self.model = self.repo / "pkg/model.py"
        self.model.parent.mkdir()
        self.model.write_bytes(b"x = 1\r\n")
        (self.repo / ".gitignore").write_text("ignored/\n")
        (self.repo / "delete").write_text("deleted")
        subprocess.run(["git", "init", "-q"], cwd=self.repo, check=True)
        subprocess.run(["git", "add", "-A"], cwd=self.repo, check=True)
        (self.repo / "delete").unlink()

    def check(self, *checks, timeout=4):
        return fixchecks.validate(self.repo, self.before, self.after, list(checks), self.out, timeout)

    def reproduce(self, test, *saved):
        output = Path(tempfile.mkdtemp(dir=self.out))
        return fixchecks.validate(self.repo, self.before, self.after, [test, *saved], output, 10, reproduce=True)

    def test_unittest_matches_real_ids_despite_noise_and_handles_missing_skipped_and_empty(self):
        test = [sys.executable, "-m", "unittest", "discover", "-p", "test_*.py", "-v"]
        (self.repo / "testproof.py").write_text("raise AssertionError('wrong recorder')\n")
        fixture = self.repo / "test_train.py"
        start = ("import atexit, unittest\nfrom pkg.model import x\n"
                 "atexit.register(print, 'diagnostics' * 3000)\n"
                 "class Train(unittest.TestCase):\n"
                 "    if x == 1:\n"
                 "        def test_original(self): self.fail()\n"
                 "    else:\n")
        fixture.write_text(start + "        def test_original(self): pass\n")
        self.assertEqual(len(self.reproduce(test, command("pass"))), 3)
        for candidate in ("pass", "def test_other(self): pass",
                          "def test_original(self): self.skipTest('skipped')",
                          "def test_original(self): self.skipTest('skipped')\n        def test_other(self): pass"):
            fixture.write_text(start + "        " + candidate + "\n")
            with self.subTest(candidate=candidate), self.assertRaises(fixchecks.NeedsPreview):
                self.reproduce(test)

    def test_unittest_needs_every_failure_and_rejects_setup_errors_or_ambiguous_evidence(self):
        test = [sys.executable, "-m", "unittest", "test_train"]
        fixture = self.repo / "test_train.py"
        header = "from pkg.model import x\nimport unittest\nclass Train(unittest.TestCase):\n"
        shared = header + "    def test_one(self): self.assertEqual(x, 2)\n"
        second = "    def test_two(self): self.assertEqual(x, 2)\n"
        fixture.write_text(shared + second)
        self.assertEqual(len(self.reproduce(test)), 2)
        for source in (shared + "    @unittest.skipIf(x == 2, 'disabled')\n" + second,
                       shared + "    def setUp(self): raise RuntimeError('broken')\n",
                       "from pkg.model import x\nraise SystemExit(2 - x)\n",
                       shared + "def load_tests(loader, tests, pattern): return unittest.TestSuite([tests, tests])\n"):
            fixture.write_text(source)
            with self.subTest(source=source), self.assertRaises(fixchecks.NeedsPreview):
                self.reproduce(test)

    @unittest.skipUnless(importlib.util.find_spec("pytest"), "optional test runner unavailable")
    def test_pytest_matches_parameterized_ids_and_rejects_skipped_or_different_cases(self):
        test = [sys.executable, "-m", "pytest", "-q", "test_train.py"]
        fixture = self.repo / "test_train.py"
        start = ("import pytest\nfrom pkg.model import x\n"
                 "def test_other(): pass\n"
                 "@pytest.mark.parametrize('n', [1, 2] if x == 1 else ")
        body = ")\ndef test_training(n): assert n <= x\n"
        fixture.write_text(start + "[1, 2]" + body)
        self.assertEqual(len(self.reproduce(test)), 2)
        for items in ("[1, 3]", "[1, pytest.param(2, marks=pytest.mark.skip)]", "[1]"):
            case = body.replace("n <= x", "n <= x or x == 2")
            fixture.write_text(start + items + case)
            with self.subTest(items=items), self.assertRaises(fixchecks.NeedsPreview):
                self.reproduce(test)

    def test_bad_or_missing_evidence_cannot_prove_success(self):
        path = self.folder / "proof"
        with self.assertRaises(fixchecks.NeedsPreview):
            fixchecks._evidence(path, 0)
        for result in ("{}", "[]", "not json", '[["a","failed"]]', '[["a","passed"],["a","passed"]]'):
            path.write_text(result)
            with self.subTest(result=result), self.assertRaises(fixchecks.NeedsPreview):
                fixchecks._evidence(path, 0)

    def test_check_sees_working_copy_only_and_each_check_gets_a_fresh_copy(self):
        (self.repo / "untracked").write_text("current")
        (self.repo / "ignored").mkdir()
        (self.repo / "ignored/local").write_text("local")
        (self.repo / ".env").write_text("private")
        (self.repo / "link").symlink_to(self.folder)
        (self.repo / "loop").symlink_to("loop")
        subprocess.run(["git", "init", "-q", "nested"], cwd=self.repo, check=True)
        (self.repo / "nested/local").write_text("private")
        check = command(r"""
assert Path("pkg/model.py").read_bytes() == b"x = 2\r\n"
assert Path("untracked").read_text() == "current"
for name in (".git", ".env", ".research-guard", "delete", "ignored", "link", "loop", "nested", "generated"):
    assert not os.path.lexists(name), name
for key in ("OPENAI_API_KEY", "OTHER_CREDENTIAL", "GIT_DIR", "PYTHONPATH", "RESEARCH_GUARD_HOME"):
    assert key not in os.environ, key
assert Path.home() == Path(os.environ["TMPDIR"]) == Path.cwd().parent / "home"
assert sys.argv[1] == "$(echo expanded)"
Path("generated").touch()
print(Path.cwd())
""", "$(echo expanded)")
        with patch.dict(os.environ, {"OPENAI_API_KEY": "secret", "OTHER_CREDENTIAL": "private",
                                     "GIT_DIR": "/bad", "PYTHONPATH": "/bad", "RESEARCH_GUARD_HOME": "/bad"}):
            self.assertEqual(len(self.check(check, check)), 2)
        for log in ("check-1.log", "check-2.log"):
            self.assertFalse(Path((self.out / log).read_text().strip()).exists())
        self.assertEqual(self.model.read_bytes(), b"x = 1\r\n")
        self.assertFalse((self.repo / "generated").exists())

    def test_invalid_checks_and_stale_sources_are_rejected_before_launch(self):
        for checks in ([], [[]], [[""]], ["echo fail"]):
            with self.subTest(checks), self.assertRaisesRegex(ValueError, "argument list"):
                self.check(*checks)
        with self.assertRaisesRegex(ValueError, "relative project paths"):
            self.check([sys.executable, str(self.model)])
        for limit in ("MAX_FILES", "MAX_FILE", "MAX_TOTAL"):
            with patch.object(fixchecks, limit, 1), self.assertRaisesRegex(ValueError, "too large"):
                self.check(command("pass"))
        self.model.write_bytes(b"x = 1\n")
        with self.assertRaisesRegex(ValueError, "stale"):
            self.check(command("pass"))
        self.assertFalse(list(self.out.iterdir()))

    def test_no_edits_through_links_or_outside_checkout(self):
        self.model.parent.rename(self.folder / "original")
        self.model.parent.symlink_to(self.folder / "original")
        with self.assertRaisesRegex(ValueError, "missing or excluded"):
            self.check(command("pass"))
        self.model.parent.unlink()
        (self.folder / "original").rename(self.model.parent)
        os.link(self.model, self.folder / "alias")
        with self.assertRaisesRegex(ValueError, "hard link"):
            self.check(command("pass"))
        (self.folder / "alias").unlink()
        self.before = self.after = {"../outside": "a"}
        with self.assertRaisesRegex(ValueError, "missing or excluded"):
            self.check(command("pass"))
        self.assertFalse(list(self.out.iterdir()))

    def test_exit_zero_does_not_clear_modified_inputs(self):
        with self.assertRaisesRegex(ValueError, "altered its input"):
            self.check(command("Path('pkg/model.py').write_text('x = 3')"))
        self.assertEqual(self.model.read_bytes(), b"x = 1\r\n")

    def test_exit_zero_with_empty_or_all_skipped_tests_is_incomplete(self):
        for check in (command("print('Ran 0 tests in 0.000s\\n\\nOK')"),
                      command("print('Ran 0 tests in 0.001s\\n\\nOK'); print('x' * 24000)"),
                      command("print('collected 0 items')"),
                      command("print('Ran 1 test in 0.001s\\n\\nOK (skipped=1)')"),
                      command("print('0 passed, 0 failed')"),
                      command("print('===== no tests ran in 0.01s =====')"),
                      command("print('===== 10 skipped in 0.01s =====')")):
            with self.subTest(check), self.assertRaisesRegex(ValueError, "No tests ran"):
                self.check(check)
            (self.out / "check-1.log").unlink()
        self.check(command("print('Ran 2 tests in 0.001s\\n\\nOK (skipped=1)')"),
                   command("print('10 passed, 0 failed')"),
                   command("print('There were no tests for this condition.')"))

    def test_project_changes_during_check_require_a_fresh_run(self):
        for source in (self.model, self.repo / "added"):
            with self.subTest(source), patch.object(fixchecks, "_run", side_effect=lambda *a: source.touch()), \
                    self.assertRaisesRegex(ValueError, "changed during"):
                self.check(command("pass"))

    def test_failure_and_missing_executable_leave_logs_and_skip_remaining_checks(self):
        with self.assertRaisesRegex(ValueError, "exit code 12"):
            self.check(command("print('trace', file=sys.stderr)\nsys.exit(12)"), command("pass"))
        log = self.out / "check-1.log"
        self.assertEqual(log.read_text().strip(), "trace")
        self.assertFalse((self.out / "check-2.log").exists())
        log.unlink()
        with self.assertRaisesRegex(ValueError, "Could not start"):
            self.check(["/no-such-check-here"])
        self.assertIn("Could not start", log.read_text())

    def test_success_and_timeout_both_clean_up_helpers(self):
        lock = self.folder / "child.lock"
        child = ("import fcntl, time; f = open(%r, 'w'); fcntl.flock(f, fcntl.LOCK_EX); "
                 "print('ready', flush=True); time.sleep(10)") % str(lock)
        start = ("import subprocess, time\n"
                 f"p = subprocess.Popen([sys.executable, '-c', {child!r}], stdout=subprocess.PIPE)\n"
                 "print(p.stdout.readline().decode().strip(), flush=True)\n")
        for wait in (False, True):
            with self.subTest(wait=wait):
                if wait:
                    with self.assertRaisesRegex(ValueError, "timed out"):
                        self.check(command(start + "time.sleep(10)"), timeout=1)
                else:
                    self.check(command(start))
                log = self.out / "check-1.log"
                self.assertEqual(log.read_text().strip(), "ready")
                log.unlink()
                with lock.open() as handle:
                    deadline = time.monotonic() + 1
                    while True:
                        try:
                            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            break
                        except BlockingIOError:
                            if time.monotonic() > deadline:
                                self.fail("Helper survived the check")
                            time.sleep(0.01)
