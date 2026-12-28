"""Test five-way DeepSeek brainstorming via fake Go billing and inference responses."""
from collections import Counter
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
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/research-guard/scripts"))
import guard
import opencode_go
import swarm


FLASH = "deepseek-v4.1-flash"
PRO = "deepseek-v4-pro"


class SwarmTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.runs = self.root / "runs"
        self.work = self.root / "work"
        self.work.mkdir()
        self.store = self.root / "opencode/auth.json"
        self.store.parent.mkdir()
        self.store.write_text(json.dumps({"opencode-go": {"type": "api", "key": "fixture-go-key"}}))
        stack.enter_context(patch.dict(os.environ, {"XDG_DATA_HOME": str(self.root)}))
        stack.callback(os.chdir, Path.cwd())
        stack.callback(os.umask, os.umask(0o077))
        stack.callback(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))
        os.chdir(self.work)
        stack.enter_context(patch("socket.create_connection", side_effect=AssertionError("unexpected network")))
        stack.enter_context(patch.object(guard, "run_provider", side_effect=AssertionError("unexpected fallback")))
        self.request = stack.enter_context(patch.object(opencode_go, "request", side_effect=self.reply))
        self.extra_usage = False
        self.bad_pro = False
        self.incomplete = set()
        self.pro_answer = None
        self.effort = "high"
        self.barrier = None
        self.posts = []

    def reply(self, method, path, key, deadline, payload=None, session=None):
        if path == "/console/api/go/status":
            return json.dumps({"useBalance": self.extra_usage}).encode()
        if path == "/inference/go/v1/usage":
            return json.dumps({"usage": {p: {"status": "ok"} for p in ("rolling", "weekly", "monthly")}}).encode()
        self.assertEqual((method, path), ("POST", "/inference/go/openai/v1/chat/completions"))
        self.assertNotIn("tools", payload)
        message, = payload["messages"]
        model, prompt = payload["model"], message["content"]
        self.assertEqual(payload["reasoning_effort"], self.effort)
        answer = "Run a control. Trial " + hashlib.sha256(prompt.encode()).hexdigest()[:12]
        if model == PRO and self.pro_answer:
            answer = self.pro_answer
        self.posts.append((model, prompt, answer))
        if self.barrier:
            self.barrier.wait()
        billing = "balance" if self.bad_pro and model == PRO else "go"
        finish = "length" if any(role in prompt for role in self.incomplete) else "stop"
        return json.dumps({
            "model": model,
            "usage": {"cost": 0, "opencode": {"billing_source": billing}},
            "choices": [{"finish_reason": finish, "message": {"content": answer}}],
        }).encode()

    def swarm(self, *args, expected=0):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            try:
                rc = guard.main(["brainstorm", "--swarm", *map(str, args), "--runs-dir", str(self.runs)])
            except SystemExit as stopped:
                rc = stopped.code
        shown = out.getvalue() + err.getvalue()
        self.assertEqual(rc, expected, shown)
        self.assertNotIn("fixture-go-key", shown)
        return shown

    def verify(self, run, allow_partial=False):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(guard.verify(run, allow_partial=allow_partial), 0)
        return out.getvalue()

    def test_exact_brief_to_five_simultaneous_reviewers_and_no_implicit_repository(self):
        self.barrier = threading.Barrier(5, timeout=5)
        original = '  Compare "mean" vs. median.\r\nKeep σ fixed.\r\n'
        Path("brief.md").write_bytes(original.encode())
        Path("train.py").write_text("private_unselected_marker = 10")
        shown = self.swarm("--brief", "brief.md")
        self.assertFalse(self.barrier.broken)
        self.assertEqual(Counter(model for model, _, _ in self.posts), {FLASH: 4, PRO: 1})
        self.assertEqual(len({prompt for _, prompt, _ in self.posts}), 5)
        for _, prompt, _ in self.posts:
            self.assertIn(original, prompt)
            self.assertNotIn("private_unselected_marker", prompt)
            self.assertNotIn(str(self.root), prompt)
        run, = self.runs.iterdir()
        self.assertIn(str(run / "index.md"), shown)
        self.assertIn("5/5", shown)
        index = (run / "index.md").read_text()
        reports = [p for p in run.rglob("*.md") if p.name != "index.md"]
        self.assertEqual(len(reports), 5)
        for report in reports:
            self.assertIn(report.relative_to(run).as_posix(), index)
        for _, _, answer in self.posts:
            self.assertEqual(sum(answer in path.read_text() for path in reports), 1)
        self.store.unlink()
        self.request.reset_mock()
        self.verify(run)
        self.request.assert_not_called()

    def test_repo_is_filtered_and_a_changed_source_invalidates_approval(self):
        def git(*args):
            subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=Fixture",
                            "-c", "user.email=test@example.org", *args], capture_output=True, check=True)

        git("init", "-q")
        Path("train.py").write_text("batch_size = 32\n")
        Path(".gitignore").write_text("ignored.py\n")
        git("add", ".")
        git("commit", "-qm", "base")
        Path(".env").write_text("KEY=private-env-marker\n")
        Path("auth.json").write_text('{"key":"private-auth-marker"}')
        Path("ignored.py").write_text("private_ignored_marker = True\n")
        Path("binary.dat").write_bytes(b"\0private-binary-marker")
        (self.root / "outside.py").write_text("private_external_marker = 17")
        Path("linked.py").symlink_to(self.root / "outside.py")
        args = ("Improve the training schedule.", "--repo", ".")
        shown = self.swarm(*args, "--prepare-only")
        match = re.search(r"Request ID: ([0-9a-f]{64})", shown)
        self.assertIsNotNone(match, shown)
        self.assertIn("bytes", shown.lower())
        preview, = self.runs.iterdir()
        self.verify(preview)
        self.assertFalse(list(preview.rglob("response.md")))
        self.swarm(*args, "--effort", "max", "--expect", match[1], expected=2)
        Path("train.py").write_text("batch_size = 64\n")
        self.swarm(*args, "--expect", match[1], expected=2)
        self.request.assert_not_called()
        Path("train.py").write_text("batch_size = 32\n")
        self.swarm(*args, "--expect", match[1])
        self.assertEqual(len(self.posts), 5)
        prompts = "\n".join(prompt for _, prompt, _ in self.posts)
        self.assertIn("batch_size = 32", prompts)
        for marker in ("private-env-marker", "private-auth-marker", "private_ignored_marker",
                       "private-binary-marker", "private_external_marker"):
            self.assertNotIn(marker, prompts)

    def test_the_limit_counts_all_five_utf8_prompts_including_the_instructions(self):
        topic = "Keep σ fixed while comparing baselines."
        self.swarm(topic)
        total = sum(len(prompt.encode()) for _, prompt, _ in self.posts)
        self.request.reset_mock()
        self.swarm(topic, "--max-input-bytes", total - 1, expected=2)
        self.swarm(topic, "--max-input-bytes", total, "--prepare-only")
        self.swarm("Δ" * 16_385, expected=2)
        self.request.assert_not_called()

    def test_a_wrong_pro_receipt_is_not_retried_or_presented_as_a_complete_result(self):
        self.bad_pro = True
        shown = self.swarm("Identify three alternative baselines.", expected=1)
        self.assertIn("4/5", shown)
        self.assertEqual(Counter(model for model, _, _ in self.posts), {FLASH: 4, PRO: 1})
        run, = self.runs.iterdir()
        index = (run / "index.md").read_text()
        self.assertIn("partial", index.lower())
        self.assertIn("No verified report", index)
        for model, _, answer in self.posts:
            if model == PRO:
                self.assertFalse(any(answer in path.read_text() for path in run.rglob("*.md")))
        with self.assertRaises(ValueError):
            self.verify(run)
        self.verify(run, allow_partial=True)

    def partial(self, *args):
        self.incomplete = {swarm.TRACKS[slug][2] for slug in ("02-bottleneck", "05-wildcards")}
        shown = self.swarm("Try σ = 1.\r\nKeep this exact brief.", *args, expected=1)
        self.assertIn("3/5", shown)
        self.assertIn("--retry", shown)
        self.incomplete.clear()
        self.posts.clear()
        self.request.reset_mock()
        run, = self.runs.iterdir()
        return run

    def test_selective_retry_reuses_only_original_snapshot_and_merges_verified_replies(self):
        self.effort = "max"
        Path("notes.md").write_text("Keep this measurement.")
        subprocess.run(["git", "init", "-q"], check=True)
        for n in range(14):
            Path(f"model{n}.py").write_text(f"metric = {n}  # baseline test feature design architecture\n")
        run = self.partial("--repo", ".", "--evidence", "notes.md", "--effort", "max")
        before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
        Path("notes.md").unlink()
        for path in Path(".").glob("*.py"):
            path.write_text("never resend the checkout")
        args = ("--retry", run)
        shown = self.swarm(*args, "--prepare-only")
        preview = Path(re.search(r"Run directory: (.*)", shown)[1])
        self.verify(preview)
        token = re.search(r"Request ID: (\w+)", shown)[1]
        self.swarm(*args, "--max-input-bytes", 10, "--expect", token, expected=2)
        self.swarm(*args, "--expect", "incorrect", expected=2)
        self.swarm(*args, expected=1)  # no terminal and no approval
        self.request.assert_not_called()
        shown = self.swarm(*args, "--expect", token)
        merged = Path(re.search(r"Run directory: (.*)", shown)[1])
        self.assertIn("5/5", self.verify(merged))
        self.assertEqual(before, {p: p.read_bytes() for p in run.rglob("*") if p.is_file()})
        self.assertEqual(Counter(m for m, _, _ in self.posts), {FLASH: 1, PRO: 1})
        for model, prompt, _ in self.posts:
            track = "02-bottleneck" if model == FLASH else "05-wildcards"
            self.assertEqual(prompt.encode(), (preview / track / "prompt.txt").read_bytes())
            self.assertIn("Try σ = 1.\r\nKeep this exact brief.", prompt)
            self.assertIn("Keep this measurement.", prompt)
            self.assertNotIn("never resend", prompt)
            self.assertLess(len(prompt.encode()), len(before[run / track / "prompt.txt"]))
            self.assertEqual(prompt.count('"path":'), 1)
        for track in ("01-thesis", "03-robustness", "04-scale"):
            for name in ("stdout.json", "response.md", "prompt.txt"):
                self.assertEqual((merged / track / name).read_bytes(), before[run / track / name])
        manifest = json.loads((merged / "manifest.json").read_bytes())
        self.assertEqual(manifest["retry"]["input_bytes"], sum(len(p.encode()) for _, p, _ in self.posts))
        self.assertIn("Kept 3", (merged / "index.md").read_text())
        manifest["retry"]["tracks"] = ["01-thesis"]
        (merged / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            self.verify(merged)

    def test_retry_rejects_incompatible_inputs_or_damaged_source_before_dispatch(self):
        run = self.partial()
        self.swarm("--retry", run, "--repo", ".", expected=2)
        self.swarm("--retry", run, "--effort", "max", expected=2)
        self.swarm("--retry", run, "Replace the brief", expected=2)
        for target in ("02-bottleneck/prompt.txt", "01-thesis/response.md", "04-scale/stdout.json", "index.md"):
            path = run / target
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            self.swarm("--retry", run, "--prepare-only", expected=2)
            path.write_bytes(original)
        prompt = run / "05-wildcards/prompt.txt"
        original = self.root / "another-file"
        prompt.rename(original)
        prompt.symlink_to(original)
        self.swarm("--retry", run, "--prepare-only", expected=2)
        self.request.assert_not_called()

    def test_no_retry_for_prepared_or_finished_runs(self):
        for flags in (["--prepare-only"], []):
            shown = self.swarm("Which experiment?", *flags)
            run = Path(re.search(r"Run directory: (.*)", shown)[1])
            self.request.reset_mock()
            self.swarm("--retry", run, "--prepare-only", expected=2)
            self.request.assert_not_called()

    def test_explicit_retry_after_no_replies_rechecks_go_policy(self):
        self.extra_usage = True
        self.swarm("Compare baselines.", expected=1)
        run, = self.runs.iterdir()
        self.request.reset_mock()
        shown = self.swarm("--retry", run, "--prepare-only")
        self.request.assert_not_called()
        self.assertIn("0 of 5", shown)
        self.swarm("--retry", run, "--expect", re.search(r"Request ID: (\w+)", shown)[1], expected=1)
        self.assertEqual(self.request.call_count, 5)
        self.assertFalse(self.posts)

    def test_mac_retry_button_and_cancellation_never_loop_or_dispatch_finished_tracks(self):
        run = self.partial()
        with patch.object(sys, "platform", "darwin"), patch("swarm.subprocess.run") as dialog:
            dialog.return_value = subprocess.CompletedProcess([], 0, "Keep results\n")
            self.swarm("--retry", run, "--dialog", expected=1)
            self.request.assert_not_called()
            summary = dialog.call_args.args[0][-1]
            self.assertIn("Core bottleneck", summary)
            self.assertIn(PRO, summary)
            self.assertNotIn("Try σ", summary)
            dialog.return_value = subprocess.CompletedProcess([], 0, "Retry missing\n")
            self.bad_pro = True
            shown = self.swarm("--retry", run, "--dialog", expected=1)
            self.assertIn("4/5", shown)
            self.assertEqual(dialog.call_count, 2)
            self.assertEqual(len(self.posts), 2)
            newer = Path(re.search(r"Run directory: (.*)", shown)[1])
            self.bad_pro = False
            self.posts.clear()
            self.swarm("--retry", newer, "--dialog")
            self.assertEqual([m for m, _, _ in self.posts], [PRO])

    def test_terminal_keeps_results_by_default_and_offers_only_one_retry(self):
        class Terminal(io.StringIO):
            def isatty(self):
                return True

        with patch("sys.stdin", Terminal()), patch("io.StringIO", Terminal):
            with patch("builtins.input", return_value="") as choose:
                self.bad_pro = True
                self.swarm("Consider other baselines.", expected=1)
                choose.assert_called_once()
                self.assertEqual(len(self.posts), 5)
            with patch("builtins.input", return_value="r") as choose:
                self.swarm("Consider other baselines.", expected=1)
                choose.assert_called_once()
                self.assertEqual(len(self.posts), 11)

    def test_credential_in_one_reply_is_withheld_from_all_saved_files(self):
        self.pro_answer = "For example, use password = 'private12345' in this script."
        shown = self.swarm("Measure baseline feasibility.", expected=1)
        self.assertIn("4/5", shown)
        self.assertNotIn("private12345", shown)
        self.assertFalse(any(b"private12345" in f.read_bytes() for f in self.runs.rglob("*") if f.is_file()))
        run, = self.runs.iterdir()
        self.verify(run, allow_partial=True)

    def test_extra_usage_blocks_every_completion(self):
        self.extra_usage = True
        self.swarm("Compare two feature encoders.", expected=1)
        self.assertFalse(self.posts)
        run, = self.runs.iterdir()
        with self.assertRaises(ValueError):
            self.verify(run, allow_partial=True)

    def test_recorded_model_cost_effort_and_input_size_must_match_the_run(self):
        self.swarm("Compare retrieval methods.")
        run, = self.runs.iterdir()
        path = run / "manifest.json"
        original = path.read_text()
        for key, value in (("model", "opencode-go/deepseek-v4.1-flash-fast"), ("balance_cost_usd", False),
                           ("requested_effort", "max"), ("input_bytes", 1)):
            with self.subTest(key=key):
                manifest = json.loads(original)
                target = manifest if key == "input_bytes" else next(iter(manifest["reports"].values()))
                target[key] = value
                path.write_text(json.dumps(manifest))
                with self.assertRaises(ValueError):
                    self.verify(run)

    def test_one_damaged_report_or_receipt_invalidates_the_run_even_in_partial_mode(self):
        self.effort = "max"
        self.swarm("Propose one experiment.", "--effort", self.effort)
        run, = self.runs.iterdir()
        answer = next(p for p in run.rglob("*.md") if p.name != "index.md")
        receipt = next(run.rglob("stdout.json"))
        for path in (answer, receipt, run / "index.md", run / "brief.txt", next(run.rglob("prompt.txt"))):
            with self.subTest(file=path):
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                for partial in (False, True):
                    with self.assertRaises(ValueError):
                        self.verify(run, allow_partial=partial)
                path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
