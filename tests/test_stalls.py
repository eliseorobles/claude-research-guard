"""Replay tool events without running commands, contacting reviewers or reading transcripts."""
from itertools import product
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/research-guard/scripts"))
from stalls import observe


class StallTests(unittest.TestCase):
    def setUp(self):
        self.state = {}
        self.serial = 0

    def event(self, command="pytest tests/test_train.py", *, name="Bash", error=None, **values):
        self.serial += 1
        record = {"hook_event_name": "PostToolUseFailure" if error is not None else "PostToolUse",
                  "tool_name": name, "tool_use_id": f"private-id-{self.serial}", "error": error,
                  "tool_input": {"command": command}, **values}
        result = observe(self.state, record)
        self.state = json.loads(json.dumps(self.state))
        return result

    def check_three(self, kind, *args, **kwargs):
        for _ in range(2):
            self.assertIsNone(self.event(*args, **kwargs))
        warning = self.event(*args, **kwargs)
        self.assertEqual((warning["kind"], warning["count"]), (kind, 3))
        self.assertTrue(warning["message"])
        for _ in range(3):
            self.assertIsNone(self.event(*args, **kwargs))
        return warning

    def test_failed_commands_and_environment_problems(self):
        self.check_three("command_retry", "python train.py", error="ValueError")
        self.check_three("environment_retry", "test_app", error="Command timed out after 120s")
        self.check_three("environment_retry", "pytest", error="No module named pytest")
        self.check_three("environment_retry", "pytest", name="PowerShell", error="pytest is not recognized")

    def test_mixed_failures_warn_once_at_three_using_the_latest_hint(self):
        errors = {"No module named data": "environment_retry", "AssertionError": "command_retry"}
        for sequence in product(errors, repeat=3):
            with self.subTest(sequence=sequence):
                self.state = {}
                alerts = [(i, alert["kind"]) for i, error in enumerate((*sequence, *errors, *errors), 1)
                          if (alert := self.event(error=error))]
                self.assertEqual(alerts, [(3, errors[sequence[-1]])])

    def test_mixed_failures_respect_duplicate_ids_other_commands_and_progress(self):
        for progress in ("Edit", "Bash"):
            self.assertIsNone(self.event(error="timeout"))
            self.assertIsNone(self.event(tool_response={"is_error": True, "stderr": "AssertionError"},
                                         tool_use_id=progress))
            self.assertIsNone(self.event(error="timeout", tool_use_id=progress))
            self.assertIsNone(self.event("pytest other", error="timeout"))
            self.assertIsNone(self.event(name=progress))
            self.check_three("environment_retry", error="timeout")
            self.assertIsNone(self.event(name="Write"))

    def test_successful_retry_resets_stale_failures_and_is_the_first_success(self):
        self.check_three("command_retry", error="AssertionError")
        self.check_three("repeated_test")
        self.check_three("command_retry", error="AssertionError")

    def test_different_commands_and_review_targets_do_not_accumulate_together(self):
        for _ in range(2):
            for path in ("A", "a", "b"):
                self.assertIsNone(self.event("pytest " + path))
                self.assertIsNone(self.event(name="Agent", tool_input={"prompt": "Review " + path}))
        self.assertEqual(self.event("pytest A")["kind"], "repeated_test")
        self.assertEqual(self.event(name="Task", tool_input={"prompt": "Review  A\n"})["kind"], "repeated_review")

    def test_writes_reset_even_after_warning_and_old_tool_ids_do_not_replay(self):
        for name in ("Edit", "MultiEdit", "Write", "NotebookEdit"):
            self.assertIsNone(self.event(name=name, tool_use_id=name))
            for _ in range(4):
                self.assertIsNone(self.event(tool_use_id=name + "1"))
            self.assertIsNone(self.event(name=name, error="Could not edit"))
            self.assertIsNone(self.event())
            self.assertIsNone(self.event(name=name, tool_use_id=name))
            self.assertEqual(self.event()["kind"], "repeated_test")
        self.assertIsNone(self.event("git restore train.py"))
        self.check_three("repeated_test")

    def test_test_runners_and_review_commands(self):
        for command in ("python3 -m unittest discover -s tests", "uv run pytest -q", "npm test", "go test ./...",
                        "swift test", "xcodebuild -scheme Example test"):
            self.check_three("repeated_test", command)
        for command in ('python3 "$guard/guard.py" audit --base main', "research-guard crosscheck --brief file",
                        "./guard.py review --brief file"):
            self.check_three("repeated_review", command)
        self.check_three("repeated_review", name="Agent",
                         tool_input={"subagent_type": "code-reviewer", "prompt": "Check the login flow."})

    def test_matching_research_questions_only_and_no_raw_queries_in_state(self):
        for i in range(4):
            self.assertIsNone(self.event(name="WebFetch", tool_input={"url": "https://example.org",
                                                                    "prompt": f"private topic {i}"}))
        self.check_three("repeated_research", name="WebSearch", tool_input={"query": "private topic"})
        self.check_three("repeated_research", name="WebFetch", error="unavailable",
                         tool_input={"url": "https://example.org", "prompt": "private topic"})
        self.check_three("repeated_research", name="Agent", tool_input={"prompt": "Research private topic"})
        self.check_three("repeated_research", "research-guard research --brief private.md")
        self.assertNotIn("private", json.dumps(self.state))
        self.assertNotIn("example.org", json.dumps(self.state))

    def test_ignored_events_and_background_launches(self):
        for _ in range(4):
            for command in ("cat tests.py", "echo pytest", "pytest && echo OK", "pytest --help", "pytest --version",
                            "python3 guard.py research",
                            "python3 guard.py audit --base main --prepare-only", "pytest &", "python3 'pytest"):
                self.assertIsNone(self.event(command))
            self.assertIsNone(self.event(name="Task", tool_input={"prompt": "Write code for A"}))
            self.assertIsNone(self.event(name="Agent", tool_input={"prompt": "Review A", "run_in_background": True}))
            self.assertIsNone(self.event(tool_response={"backgroundTaskId": "abc"}))
            self.assertIsNone(self.event(tool_response={"interrupted": True}))
            self.assertIsNone(self.event(error="cancelled", is_interrupt=True))
            self.assertIsNone(self.event(hook_event_name="PreToolUse"))
            self.assertIsNone(self.event(tool_input=None))
        self.check_three("repeated_test")

    def test_state_and_alerts_do_not_contain_command_text_prompts_errors_or_ids(self):
        retry = self.check_three("command_retry", "python private.py", error="private details")
        review = self.check_three("repeated_review", name="Agent", tool_input={"prompt": "Review private evidence"})
        self.assertNotIn("private", json.dumps([self.state, retry, review]))
        for i in range(300):
            self.event("pytest " + str(i))
        self.assertLess(len(json.dumps(self.state)), 6000)


if __name__ == "__main__":
    unittest.main()
