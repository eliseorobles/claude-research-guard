import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/research-guard/scripts"))
import guard


class PacketTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.brief = self.work / "brief.md"
        self.brief.write_text("Investigate missing encoder cache hits.")
        self.evidence = self.work / "trace.ndjson"
        self.trace = b'{"n": 1}\r\n{"n": 2}\r\n'
        self.evidence.write_bytes(self.trace)
        self.args = argparse.Namespace(command="crosscheck", evidence=[self.evidence],
                                       brief=self.brief, prepare_only=False, max_input_bytes=131072,
                                       runs_dir=self.work / "runs", codex_model=None, agy_model=None,
                                       timeout=5)

    def run_guard(self, provider):
        with patch.object(guard, "run_provider", side_effect=provider), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            status = guard.run(self.args)
        run_dir, = self.args.runs_dir.iterdir()
        return status, run_dir

    def test_same_packet_survives_project_changes_and_report_tampering_is_detected(self):
        calls = []

        def reviewer(provider, model, prompt, out, timeout, research):
            calls.append((provider, prompt, research))
            self.evidence.write_bytes(b"Later project edit")
            for name in ("stdout.jsonl", "stderr.log", "response.md"):
                (out / name).write_text(f"{provider} {name}")
            return {"status": "ok"}

        status, run_dir = self.run_guard(reviewer)
        self.assertEqual(status, 0)
        self.assertEqual([c[0] for c in calls], ["codex", "agy"])
        self.assertEqual(calls[0][1:], calls[1][1:])
        self.assertEqual(calls[0][1], (run_dir / "prompt.txt").read_text())
        self.assertEqual(json.loads(calls[0][1].split("\n\n", 1)[1])[1]["content"].encode(), self.trace)
        self.assertEqual((run_dir / "inputs/E1.txt").read_bytes(), self.trace)
        self.assertEqual(guard.verify(run_dir), 0)
        (run_dir / "agy/response.md").write_text("Replaced later")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            guard.verify(run_dir)

    def test_failure_does_not_skip_the_other_review_or_become_a_success(self):
        def reviewer(provider, model, prompt, out, timeout, research):
            if provider == "codex":
                raise OSError("unavailable")
            for name in ("stdout.jsonl", "stderr.log", "response.md"):
                (out / name).write_text(f"{provider} {name}")
            return {"status": "ok"}

        status, run_dir = self.run_guard(reviewer)
        manifest = json.loads((run_dir / "manifest.json").read_text())
        self.assertEqual(status, 1)
        self.assertEqual(manifest["status"], "error")
        self.assertEqual(manifest["providers"]["agy"]["status"], "ok")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            guard.verify(run_dir)
        self.assertEqual(guard.verify(run_dir, allow_partial=True), 0)

    def test_audit_single_provider_and_duplicate_basename_disambiguation(self):
        before_dir = self.work / "before"
        after_dir = self.work / "after"
        before_dir.mkdir()
        after_dir.mkdir()
        e1 = before_dir / "config.json"
        e2 = after_dir / "config.json"
        e1.write_text('{"resolution": 1024}\n')
        e2.write_text('{"resolution": 512}\n')
        self.args.command = "audit"
        self.args.provider = "agy"
        self.args.evidence = [e1, e2]

        calls = []

        def reviewer(provider, model, prompt, out, timeout, research):
            calls.append((provider, prompt, research))
            for name in ("stdout.jsonl", "stderr.log", "response.md"):
                (out / name).write_text(f"{provider} {name}")
            return {"status": "ok"}

        status, run_dir = self.run_guard(reviewer)
        self.assertEqual(status, 0)
        self.assertEqual([c[0] for c in calls], ["agy"])
        self.assertFalse(calls[0][2])
        packet = json.loads(calls[0][1].split("\n\n", 1)[1])
        self.assertEqual([item["name"] for item in packet], ["brief.md", "before/config.json", "after/config.json"])
        self.assertEqual(guard.verify(run_dir), 0)

    def test_prepare_only_is_local_and_packet_verifies(self):
        self.args.prepare_only = True
        status, path = self.run_guard(AssertionError("must not dispatch"))
        self.assertEqual(status, 0)
        self.assertEqual(guard.verify(path), 0)
        self.assertFalse((path / "codex").exists())

    def test_oversized_binary_and_missing_inputs_fail_before_dispatch(self):
        for data, size in ((b"x" * 100, 64), (b"\xff", 1024), (b"\0", 1024), (None, 1024)):
            with self.subTest(data=data, size=size):
                if data is None:
                    self.evidence.unlink()
                else:
                    self.evidence.write_bytes(data)
                self.args.max_input_bytes = size
                with patch.object(guard, "run_provider") as runner, self.assertRaises(ValueError):
                    guard.run(self.args)
                runner.assert_not_called()
                self.assertFalse(self.args.runs_dir.exists())


if __name__ == "__main__":
    unittest.main()
