"""Exercise the adapters through executable CLI fixtures, with no provider account."""

import json
import os
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/research-guard/scripts"))
from providers import AGY_AGENT, DEFAULT_MODELS, check_text_integrity, observe, run_provider, select_model

THREAD = "01a29a98-7975-7143-97ed-aeb5d05730f4"
# Codex writes this file itself; the --json stream names neither the model nor the effort.
WRITE_SESSION = f"""\
def session(model="gpt-6.3-astra", effort="high", thread="{THREAD}", version="0.177.1", turns=1):
    folder = Path(os.environ["CODEX_HOME"]) / "sessions/2026/12/21"
    folder.mkdir(parents=True, exist_ok=True)
    rows = [("session_meta", {{"id": thread, "cli_version": version, "creator_account_id": "acct"}})]
    rows += [("turn_context", {{"model": model, "effort": effort, "cwd": "/x"}})] * turns
    rows += [("response_item", {{"type": "message", "content": packet}})]
    (folder / f"rollout-2026-12-21T15-53-33-{{thread}}.jsonl").write_text(
        "".join(json.dumps({{"type": kind, "payload": payload}}) + "\\n" for kind, payload in rows))
    store = Path(os.environ["CODEX_HOME"]) / "database"  # codex also keeps the packet here
    store.write_text(store.read_text() + thread + packet + "\\n" if store.exists() else thread + packet + "\\n")
    print(json.dumps({{"type": "thread.started", "thread_id": thread}}))
def final(text):
    print('{{"type":"turn.completed"}}')
    Path(args[args.index("--output-last-message") + 1]).write_text(text)
if args[0] == "delete":
    home = Path(os.environ["CODEX_HOME"])
    if (home / "broken").exists():
        sys.exit(1)
    for path in home.rglob(f"rollout-*{{args[-1]}}.jsonl"):
        path.unlink()
    store = home / "database"
    if store.exists():
        store.write_text("".join(row for row in store.read_text().splitlines(True) if not row.startswith(args[-1])))
    sys.exit(0)
"""


class ProviderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.out = self.root / "out"
        self.out.mkdir()
        environment = patch.dict(os.environ, {
            "PATH": str(self.bin), "GEMINI_API_KEY": "fixture", "OPENAI_BASE_URL": "http://elsewhere",
            "CODEX_HOME": str(self.root / "codex")})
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
                "cwd": os.getcwd(), "files": [str(p) for p in Path(".").rglob("*") if p.is_file()],
                "agent": "".join(p.read_text() for p in Path(".").rglob("*.md")),
                "inherited": sorted({"GEMINI_API_KEY", "OPENAI_BASE_URL"} & set(os.environ)),
            }), file=sys.stderr)
        """
        path = self.bin / name
        path.write_text(f"#!{sys.executable}\n" + textwrap.dedent(source)
                        + (WRITE_SESSION if name == "codex" else "") + textwrap.dedent(body))
        path.chmod(0o755)

    def test_agy_receives_one_complete_packet_and_preserves_final(self):
        self.cli("agy", """\
            model = args[args.index("--model") + 1]
            agent = args[args.index("--agent") + 1]
            print(json.dumps({"event":"init","init":{"model":model,"agent":agent,"permission_mode":"strict"}}))
            print('{"event":"step_update","step_update":{"text_delta":"partial"}}')
            print(json.dumps({"event":"result","result":{"status":"SUCCESS","response":"full\\nreport\\n"}}))
        """)
        packet = '/do-nothing\n"Quoted" evidence with a unicode arrow → and a final line.\n'
        result = run_provider("agy", None, packet, self.out, 4)
        self.assertEqual(result["status"], "ok", result)
        self.assertEqual(result["model"], "gemini-4-neon-high")
        self.assertEqual((result["observed_model"], result["observed_effort"]), ("gemini-4-neon-high", "high"))
        call = json.loads((self.out / "stderr.log").read_text())
        self.assertEqual(json.loads(call["packet"]), {"event": "user", "message": {"content": packet}})
        self.assertEqual(call["files"], [f".agents/agents/{AGY_AGENT}.md"])
        for line in (f"name: {AGY_AGENT}", "mainAgent: true", "subagent: false", "tools: []", "inheritMcp: false"):
            self.assertIn(line + "\n", call["agent"])
        self.assertEqual(call["inherited"], [])
        self.assertNotEqual(Path(call["cwd"]), self.out)
        self.assertIn("--disable-slash-commands", call["args"])
        settings = json.loads(call["args"][call["args"].index("--settings") + 1])
        self.assertEqual(settings["toolPermission"], "strict")
        self.assertEqual(settings["permissions"], {"allow": [], "deny": [
            "command(*)", "unsandboxed(*)", "read_file(*)", "write_file(*)",
            "read_url(*)", "execute_url(*)", "mcp(*)"]})
        self.assertEqual((self.out / "response.md").read_bytes(), b"full\nreport\n")
        self.assertIn("partial", (self.out / "stdout.jsonl").read_text())

    def rollouts(self):
        return list((self.root / "codex").rglob("rollout-*.jsonl"))

    def test_codex_exports_final_and_proves_model_and_effort(self):
        keep = self.root / "codex/sessions/2026/12/21/rollout-2026-12-21T10-00-00-someone-elses.jsonl"
        keep.parent.mkdir(parents=True)
        keep.write_text("{}\n")
        self.cli("codex", """\
            session()
            print('{"type":"item.completed","item":{"type":"agent_message","text":"commentary"}}')
            final("actual final")
        """)
        result = run_provider("codex", None, "private packet", self.out, 4, research=True)
        self.assertEqual(result["status"], "ok", result)
        self.assertEqual((self.out / "response.md").read_bytes(), b"actual final")
        self.assertEqual((result["model"], result["effort"]), ("gpt-6.3-astra", "high"))
        self.assertEqual((result["observed_model"], result["observed_effort"], result["cli_version"]),
                         ("gpt-6.3-astra", "high", "0.177.1"))
        call = json.loads((self.out / "stderr.log").read_text())
        self.assertEqual(call["packet"], "private packet")
        self.assertEqual(call["files"], [])
        self.assertEqual(call["inherited"], [])
        self.assertLess(call["args"].index("--search"), call["args"].index("exec"))
        self.assertEqual(call["args"][call["args"].index("--model") + 1], "gpt-6.3-astra")
        self.assertIn('model_reasoning_effort="high"', call["args"])
        self.assertIn("agents.enabled=false", call["args"])
        self.assertNotIn("--ephemeral", call["args"])
        self.assertIn("read-only", call["args"])
        self.assertEqual(call["args"][-1], "-")
        # Only this run's session goes, and its packet and account ID are not copied.
        self.assertEqual(self.rollouts(), [keep])
        self.assertEqual((self.root / "codex/database").read_text(), "")
        self.assertNotIn("warning", result)
        saved = (self.out / "session.jsonl").read_text()
        self.assertNotIn("private packet", saved)
        self.assertNotIn("acct", saved)

    def test_codex_without_proof_of_model_and_effort_fails(self):
        cases = {
            "other model": 'session(model="gpt-6-luna")',
            "other effort": 'session(effort="low")',
            "no effort": "session(effort=None)",
            "no version": "session(version=None)",
            "no turn": "session(turns=0)",
            "no session file": f"""print('{{"type":"thread.started","thread_id":"{THREAD}"}}')""",
            "no thread": "",
            "unsafe thread": """print('{"type":"thread.started","thread_id":"*"}')""",
        }
        for name, body in cases.items():
            with self.subTest(name):
                self.cli("codex", body + '\nfinal("looks fine")')
                output = self.out / name
                output.mkdir()
                result = run_provider("codex", None, "packet", output, 4)
                self.assertEqual(result["status"], "error")
                self.assertRegex(result["error"], "model|effort")
                self.assertFalse((output / "response.md").exists())
                self.assertEqual(self.rollouts(), [])

    def test_codex_session_file_is_removed_after_a_timeout(self):
        self.cli("codex", "session()\nsys.stdout.flush()\ntime.sleep(60)")
        result = run_provider("codex", None, "packet", self.out, 1)
        self.assertIn("timed out", result["error"])
        self.assertEqual(self.rollouts(), [])
        self.assertEqual((self.root / "codex/database").read_text(), "")

    def test_a_copy_that_codex_keeps_is_reported(self):
        self.cli("codex", 'session()\nfinal("a review")')
        (self.root / "codex").mkdir()
        (self.root / "codex/broken").touch()
        result = run_provider("codex", None, "packet", self.out, 4)
        self.assertEqual(result["status"], "ok", result)
        self.assertIn(f"codex delete --force {THREAD}", result["warning"])

    def test_codex_reconnect_is_not_a_failed_review(self):
        self.cli("codex", """\
            session()
            print('{"type":"error","message":"Reconnecting... 1/5"}')
            final("finished review")
        """)
        self.assertEqual(run_provider("codex", None, "packet", self.out, 4)["status"], "ok")

    def test_only_the_two_outside_model_families_may_review(self):
        self.assertEqual(DEFAULT_MODELS, {"codex": "gpt-6.3-astra", "agy": "gemini-4-neon-high"})
        self.assertEqual(select_model("agy", "gemini-helium-xhigh"), "gemini-helium-xhigh")
        for provider, model in (("agy", "claude-opus-5-5-high"), ("agy", "gpt-6.3-astra"), ("codex", "gemini-4-neon-high"),
                                ("codex", "claude-opus-5-5"), ("agy", " gemini-4-neon-high"), ("codex", "o3"),
                                ("codex", 'gpt-6"\nmodel="claude'), ("claude", "claude-opus-5-5")):
            with self.subTest(provider=provider, model=model), patch("subprocess.Popen") as popen:
                with self.assertRaises(ValueError):
                    run_provider(provider, model, "packet", self.out, 4)
                popen.assert_not_called()

    def test_saved_streams_are_checked_again_against_the_request(self):
        init = {"event": "init", "init": {"model": "gemini-4-neon-low", "agent": AGY_AGENT, "permission_mode": "strict"}}
        done = {"event": "result", "result": {"status": "SUCCESS", "response": "review"}}
        (self.out / "stdout.jsonl").write_text(json.dumps(init) + "\n" + json.dumps(done) + "\n")
        self.assertEqual(observe("agy", "gemini-4-neon-low", self.out)["observed_effort"], "low")
        with self.assertRaises(ValueError):
            observe("agy", "gemini-4-neon-high", self.out)

    def test_rejects_incomplete_and_malformed_agy_runs(self):
        good = {"model": "gemini-test-high", "agent": AGY_AGENT, "permission_mode": "strict"}
        init = {"event": "init", "init": good}
        done = {"event": "result", "result": {"status": "SUCCESS", "response": "review"}}
        cases = [
            [init], [done], [init, done, done], [init, done, "trailing garbage"],
            [init, {"event": "result", "result": {"status": "ERROR", "response": "partial"}}],
            [init, {"event": "result", "result": {"status": "SUCCESS", "response": "   "}}],
            [init, {"event": "result", "result": {"status": "SUCCESS", "response": "",
                                                 "denied_actions": [{"display_name": "Bash"}]}}],
            [{"event": "init", "init": {**good, "model": "claude-opus-5-5-high"}}, done],
            [{"event": "init", "init": {**good, "permission_mode": "auto"}}, done],
            [{"event": "init", "init": {**good, "agent": "default"}}, done],
            [{"event": "init", "init": {"model": "gemini-test-high", "permission_mode": "strict"}}, done],
        ]
        for index, events in enumerate(cases):
            with self.subTest(index=index):
                lines = [item if isinstance(item, str) else json.dumps(item) for item in events]
                self.cli("agy", "print(" + repr("\n".join(lines)) + ")")
                output = self.out / str(index)
                output.mkdir()
                result = run_provider("agy", "gemini-test-high", "packet", output, 4)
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
                self.cli("codex", "session()\n" + body + f"sys.exit({exit_code})")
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

    def run_with_child(self, output, code=None):
        import fcntl

        lock = output / "child.lock"
        child = (
            f"import fcntl, time; handle = open({str(lock)!r}, 'w'); "
            "fcntl.flock(handle, fcntl.LOCK_EX); print('ready', flush=True); time.sleep(8)"
        )
        start = textwrap.dedent(f"""\
            import subprocess
            child = subprocess.Popen([sys.executable, "-c", {child!r}], stdout=subprocess.PIPE)
            assert child.stdout.readline().strip() == b"ready"
        """)
        if code is None:
            self.cli("agy", start + "print('ready', flush=True)\ntime.sleep(8)")
        else:
            self.cli("agy", start + textwrap.dedent("""\
                model = args[args.index("--model") + 1]
                agent = args[args.index("--agent") + 1]
                print(json.dumps({"event":"init","init":{"model":model,"agent":agent,"permission_mode":"strict"}}))
                print(json.dumps({"event":"result","result":{"status":"SUCCESS","response":"review"}}))
            """) + f"sys.exit({code})")
        result = run_provider("agy", None, "packet", output, 2)
        # The child may take a moment to release its lock after the group is signalled.
        deadline = time.monotonic() + 1
        with lock.open() as handle:
            while True:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        self.fail("a reviewer child is still running")
                    time.sleep(0.01)
        return result

    @unittest.skipUnless(os.name == "posix", "POSIX process groups")
    def test_timeout_also_terminates_child_processes(self):
        result = self.run_with_child(self.out)
        self.assertIn("timed out", result["error"])
        self.assertEqual((self.out / "stdout.jsonl").read_bytes(), b"ready\n")

    @unittest.skipUnless(os.name == "posix", "POSIX process groups")
    def test_reviewer_exit_terminates_remaining_children(self):
        for code in (0, 3):
            with self.subTest(code=code):
                output = self.out / str(code)
                output.mkdir()
                result = self.run_with_child(output, code)
                self.assertEqual(result["exit_code"], code)
                self.assertEqual(result["status"], "error" if code else "ok", result)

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
                self.cli("codex", f"session()\nfinal({bad_reply!r})\n")
                output = self.out / f"deg-{idx}"
                output.mkdir()
                result = run_provider("codex", None, "packet", output, 4)
                self.assertEqual(result["status"], "error")
                self.assertIn("degenerated output", result["error"])
                self.assertFalse((output / "response.md").exists())
        self.assertIsNone(check_text_integrity("| row | 0 | 0 | 0 |\n" * 15))


if __name__ == "__main__":
    unittest.main()
