"""Exercise the adapters through executable CLI fixtures, with no provider account."""

import json
import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/research-guard/scripts"))
from providers import DEFAULT_AGY_MODEL, check_text_integrity, run_provider


class ProviderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.out = self.root / "out"
        self.out.mkdir()
        environment = patch.dict(os.environ, {"PATH": str(self.bin), "GEMINI_API_KEY": "fixture"})
        environment.start()
        self.addCleanup(environment.stop)

    def cli(self, name, body):
        source = """\
            import json, os, sys, time
            from pathlib import Path
            args = sys.argv[1:]
            packet = sys.stdin.read()
            print(json.dumps({
                "args": args, "packet": packet,
                "cwd": os.getcwd(), "files": os.listdir("."),
                "inherited_key": "GEMINI_API_KEY" in os.environ,
            }), file=sys.stderr)
        """
        path = self.bin / name
        path.write_text(f"#!{sys.executable}\n" + textwrap.dedent(source) + textwrap.dedent(body))
        path.chmod(0o755)

    def test_agy_receives_one_complete_packet_and_preserves_final(self):
        self.cli("agy", """\
            model = args[args.index("--model") + 1]
            print(json.dumps({"event":"init","init":{"model":model,"permission_mode":"strict"}}))
            print('{"event":"step_update","step_update":{"text_delta":"partial"}}')
            print(json.dumps({"event":"result","result":{"status":"SUCCESS","response":"full\\nreport\\n"}}))
        """)
        packet = '/do-nothing\n"Quoted" evidence with a unicode arrow → and a final line.\n'
        result = run_provider("agy", None, packet, self.out, 4)
        self.assertEqual(result["status"], "ok", result)
        self.assertEqual(result["model"], DEFAULT_AGY_MODEL)
        call = json.loads((self.out / "stderr.log").read_text())
        self.assertEqual(json.loads(call["packet"]), {"event": "user", "message": {"content": packet}})
        self.assertEqual(call["files"], [])
        self.assertFalse(call["inherited_key"])
        self.assertNotEqual(Path(call["cwd"]), self.out)
        self.assertIn("--disable-slash-commands", call["args"])
        settings = json.loads(call["args"][call["args"].index("--settings") + 1])
        self.assertEqual(settings["toolPermission"], "strict")
        self.assertEqual((self.out / "response.md").read_bytes(), b"full\nreport\n")
        self.assertIn("partial", (self.out / "stdout.jsonl").read_text())

    def test_codex_uses_exported_final_and_research_search(self):
        self.cli("codex", """\
            print('{"type":"thread.started","thread_id":"123"}')
            print('{"type":"item.completed","item":{"type":"agent_message","text":"commentary"}}')
            print('{"type":"turn.completed","usage":{"output_tokens":10}}')
            Path(args[args.index("--output-last-message") + 1]).write_text("actual final")
        """)
        result = run_provider("codex", "model-fixture", "packet", self.out, 4, research=True)
        self.assertEqual(result["status"], "ok", result)
        self.assertEqual((self.out / "response.md").read_bytes(), b"actual final")
        call = json.loads((self.out / "stderr.log").read_text())
        self.assertEqual(call["packet"], "packet")
        self.assertEqual(call["files"], [])
        self.assertLess(call["args"].index("--search"), call["args"].index("exec"))
        self.assertIn("model-fixture", call["args"])
        self.assertIn("read-only", call["args"])
        self.assertEqual(call["args"][-1], "-")

    def test_rejects_incomplete_and_malformed_agy_runs(self):
        init = {"event": "init", "init": {"model": "test", "permission_mode": "strict"}}
        done = {"event": "result", "result": {"status": "SUCCESS", "response": "review"}}
        cases = [
            [init], [done], [init, done, done], [init, done, "trailing garbage"],
            [init, {"event": "result", "result": {"status": "ERROR", "response": "partial"}}],
            [init, {"event": "result", "result": {"status": "SUCCESS", "response": "   "}}],
            [init, {"event": "result", "result": {"status": "SUCCESS", "response": "",
                                                 "denied_actions": [{"display_name": "Bash"}]}}],
            [{"event": "init", "init": {"model": "other", "permission_mode": "strict"}}, done],
            [{"event": "init", "init": {"model": "test", "permission_mode": "auto"}}, done],
        ]
        for index, events in enumerate(cases):
            with self.subTest(index=index):
                lines = [item if isinstance(item, str) else json.dumps(item) for item in events]
                self.cli("agy", "print(" + repr("\n".join(lines)) + ")")
                output = self.out / str(index)
                output.mkdir()
                result = run_provider("agy", "test", "packet", output, 4)
                self.assertEqual(result["status"], "error")
                self.assertTrue(result["error"])
                self.assertFalse((output / "response.md").exists())

    def test_codex_does_not_promote_partial_failed_or_missing_final(self):
        cases = [
            (['{"type":"turn.started"}'], True, 0),
            (['{"type":"error"}', '{"type":"turn.completed"}'], True, 0),
            (['{"type":"turn.completed"}'], False, 0),
            (['{"type":"turn.completed"}'], True, 1),
        ]
        for index, (events, write_final, exit_code) in enumerate(cases):
            with self.subTest(index=index):
                body = "print(" + repr("\n".join(events)) + ")\n"
                if write_final:
                    body += 'Path(args[args.index("--output-last-message") + 1]).write_text("partial")\n'
                self.cli("codex", body + f"sys.exit({exit_code})")
                output = self.out / str(index)
                output.mkdir()
                result = run_provider("codex", None, "fixture", output, 4)
                self.assertEqual(result["status"], "error")
                call = json.loads((output / "stderr.log").read_text())
                self.assertIn('web_search="disabled"', call["args"])
                self.assertNotIn("--search", call["args"])
                self.assertFalse((output / "response.md").exists())

    def test_raw_partial_output_survives_timeout(self):
        self.cli("agy", "print('started', flush=True)\ntime.sleep(60)")
        result = run_provider("agy", None, "packet", self.out, 1)
        self.assertEqual(result["status"], "error")
        self.assertIn("timed out", result["error"])
        self.assertNotEqual(result["exit_code"], 0)
        self.assertEqual((self.out / "stdout.jsonl").read_bytes(), b"started\n")
        self.assertFalse((self.out / "response.md").exists())

    @unittest.skipUnless(os.name == "posix", "POSIX process groups")
    def test_timeout_also_terminates_child_processes(self):
        import fcntl

        lock = self.root / "child.lock"
        child = (
            f"import fcntl, time; handle = open({str(lock)!r}, 'w'); "
            "fcntl.flock(handle, fcntl.LOCK_EX); print('ready', flush=True); time.sleep(8)"
        )
        self.cli("agy", f"""\
            import subprocess
            child = subprocess.Popen([sys.executable, "-c", {child!r}], stdout=subprocess.PIPE)
            print(child.stdout.readline().decode().strip(), flush=True)
            time.sleep(8)
        """)
        result = run_provider("agy", None, "packet", self.out, 2)
        self.assertIn("timed out", result["error"])
        self.assertEqual((self.out / "stdout.jsonl").read_bytes(), b"ready\n")
        # A child left running would still own this lock.
        with lock.open() as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_missing_provider_reports_failure(self):
        result = run_provider("codex", None, "packet", self.out, 1)
        self.assertEqual(result["status"], "error")
        self.assertIn("codex", result["error"])
        self.assertIsNone(result["exit_code"])

    def test_rejects_exit_zero_token_degeneration_and_corrupted_output(self):
        gibberish = " ".join(["wait let me recheck"] * 28)
        corrupted = "Clean intro\n" + ("\ufffd" * 6) + "\n"
        runaway = "Result: " + ("tok" * 90)
        for idx, bad_reply in enumerate((gibberish, corrupted, runaway)):
            with self.subTest(index=idx):
                self.cli("codex", (
                    'print(\'{"type":"turn.completed"}\')\n'
                    f'Path(args[args.index("--output-last-message") + 1]).write_text({bad_reply!r})\n'
                ))
                output = self.out / f"deg-{idx}"
                output.mkdir()
                result = run_provider("codex", None, "packet", output, 4)
                self.assertEqual(result["status"], "error")
                self.assertIn("degenerated output", result["error"])
                self.assertFalse((output / "response.md").exists())
        self.assertIsNone(check_text_integrity("| row | 0 | 0 | 0 |\n" * 15))


if __name__ == "__main__":
    unittest.main()
