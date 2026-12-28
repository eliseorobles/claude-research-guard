"""Run the Claude Code hooks as real subprocesses with JSON on stdin in throwaway git repositories."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "skills/research-guard/scripts"

# Stand-ins with the agreed interfaces. They read the real git trees, so a wrong base or head shows up.
STUBS = {
    "stub.py": '''
        import json, os
        PLAN = json.loads(os.environ.get("STUB", "{}"))
        def called(name, **details):
            with open(os.environ["STUB_LOG"], "a") as log:
                log.write(json.dumps({"call": name, **details}) + "\\n")
            print("stray output from", name)
            os.system("echo stray output from a child")
            if name in PLAN.get("crash", []):
                raise RuntimeError(name + " broke")
            if name in PLAN.get("exit", []):
                raise SystemExit(2)
            if name in PLAN.get("hang", []):
                import time
                time.sleep(60)
    ''',
    "diffcheck.py": '''
        import re, subprocess
        from stub import called, PLAN
        def collect_changes(repo, base, head=None):
            called("diffcheck", base=base, head=head)
            def diff(*args):
                return subprocess.run(["git", "diff", *args], cwd=repo, check=True, capture_output=True, text=True).stdout
            return [{"file": name, "line": 1, "kind": "setting", "name": n, "old": "", "new": v,
                     "risk": "review" if n.startswith("note") else "high"}
                    for name in diff("--name-only", "-z", base, head).split("\\0") if name
                    for n, v in re.findall(r"^[+](\\w+) = (.*)$", diff("-U0", base, head, "--", ":(literal)" + name),
                                           flags=re.M)]
        def training_files(repo, base, head=None):
            if "training_files" in PLAN.get("crash", []):
                raise RuntimeError("training_files broke")
            names = subprocess.run(["git", "diff", "--name-only", "-z", base, head], cwd=repo, check=True,
                                   capture_output=True, text=True).stdout.split("\\0")
            return {n for n in names if not n.startswith("web/")}
        def mark_disclosed(changes, message):
            return [{**c, "disclosed": c["name"] in message} for c in changes]
        def summarize(changes, limit=8):
            return [f"{c['name']} is now {c['new']}" for c in changes][:limit]
    ''',
    "audit.py": '''
        from stub import called
        def scan_files(repo, files):
            called("audit", files=files)
            return {"notes": [], "reasons": [f"frozen: {path}:{n} freezes the model" for path, text in files.items()
                    for n, line in enumerate(text.splitlines(), 1) if "requires_grad" in line]}
    ''',
    "canary.py": '''
        import json, subprocess
        from stub import called, PLAN
        def status(repo):
            return {"status": "configured" if "canary" in json.dumps(PLAN) else "not_configured"}
        def run_canary(repo):
            called("canary")
            return PLAN["canary"]
        def changed_links(repo):
            return PLAN.get("links", {})
        def advance(repo, result):
            head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
            called("advance", status=result["status"], head=head)
            return True
    ''',
}
PASSED = {"status": "pass", "reasons": [], "score": 2.31, "baseline": 2.3, "anchor": 2.3, "seconds": 1}


class HookCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        work = Path(temporary.name).resolve()
        self.repo, self.home, self.scripts, self.log = (work / n for n in ("repo", "home", "scripts", "calls.jsonl"))
        self.repo.mkdir()
        self.install()
        self.stub = {}
        self.git("init", "-q")
        self.git("config", "user.email", "sam@example.com")
        self.git("config", "user.name", "Sam")
        self.write("train.py", "lr = 1\n")
        self.write("README.md", "A project\n")
        self.commit()

    def install(self):
        self.scripts.mkdir()
        for name in ("hook.py", "redact.py", "stalls.py"):
            shutil.copy(SCRIPTS / name, self.scripts)
        for name, source in STUBS.items():
            (self.scripts / name).write_text(textwrap.dedent(source))

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.repo, check=True, capture_output=True, text=True).stdout.strip()

    def write(self, name, text):
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def commit(self):
        self.git("add", "-A")
        self.git("commit", "-qm", "work")

    def run_script(self, *args, stdin="", env=None):
        env = {**os.environ, "RESEARCH_GUARD_HOME": str(self.home), "STUB": json.dumps(self.stub),
               "STUB_LOG": str(self.log), **(env or {})}
        return subprocess.run([sys.executable, str(self.scripts / "hook.py"), *args], input=stdin, cwd=self.repo,
                              env=env, capture_output=True, text=True, timeout=60)

    def hook(self, event, session="s1", cwd=None, env=None, **fields):
        names = {"session-start": "SessionStart", "prompt-submit": "UserPromptSubmit", "stop": "Stop"}
        data = {"session_id": session, "transcript_path": "/none", "cwd": str(cwd or self.repo),
                "hook_event_name": names[event], **fields}
        done = self.run_script(event, stdin=json.dumps(data), env=env)
        self.assertEqual(done.returncode, 0, done.stderr)
        if not done.stdout:
            return None
        reply = json.loads(done.stdout)  # stdout must be exactly one JSON value
        self.assertNotIn("decision", reply)
        if event == "stop":
            self.assertEqual(list(reply), ["systemMessage"])
            self.assertLessEqual(len(reply["systemMessage"].splitlines()), 12)
            return reply["systemMessage"]
        self.assertEqual(reply["hookSpecificOutput"]["hookEventName"], names[event])
        return reply["hookSpecificOutput"]["additionalContext"]

    def prompt(self, **fields):
        return self.hook("prompt-submit", prompt="go", **fields)

    def stop(self, reply="Done.", **fields):
        return self.hook("stop", stop_hook_active=False, last_assistant_message=reply, **fields)

    def calls(self, name=None):
        rows = [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []
        return [row for row in rows if name in (None, row["call"])]

    def set_name(self, name="Sam"):
        done = self.run_script("set-name", name)
        self.assertEqual(done.returncode, 0, done.stderr)


class NameTests(HookCase):
    def test_every_start_except_compact_gives_the_name_rule(self):
        self.assertIsNone(self.hook("session-start", source="startup"))
        self.set_name()
        for source in ("startup", "resume", "clear", "fork"):
            self.assertIn('"Sam"', self.hook("session-start", source=source))
        self.assertIsNone(self.hook("session-start", source="compact"))
        self.assertIsNone(self.prompt(), "the prompt after a compact must not remind either")
        self.assertIsNone(self.hook("session-start", session="new-id", source="compact"))
        self.assertIsNone(self.prompt(session="new-id"))

    def test_a_missing_name_warns_and_the_next_prompt_repeats_the_rule(self):
        self.set_name()
        self.hook("session-start", source="startup")
        self.prompt()
        self.assertIsNone(self.stop("Sam, hello."))
        good = self.state("sessions")["name_ok"]
        self.prompt()
        self.write("train.py", "lr = 1\nnote = 2\n")
        message = self.stop("Hello, note changed.")
        self.assertTrue(message.startswith("FAIL"), message)
        self.assertIn("the last reply that had it", message)
        self.assertIn(f"1 relevant files changed; see git diff {good['tree'][:12]}", message)
        self.assertEqual(self.state("sessions")["name_ok"], good)
        self.assertIn('Begin every reply to the user with the name "Sam"', self.prompt())
        self.assertIsNone(self.stop("Sam: back."))
        self.assertIsNone(self.prompt())

    def state(self, part):
        folder = self.home / "projects" / hashlib.sha256(str(self.repo).encode()).hexdigest()[:16]
        path = next((folder / "sessions").glob("*.json")) if part == "sessions" else folder / "hook.json"
        return json.loads(path.read_text())

    def test_what_counts_as_the_name(self):
        self.set_name()
        for reply in ("Sam, done.", "**SAM** - done", "\n\n# _sam_", "Hi Sam!", "S\u200bam: ok"):
            self.assertIsNone(self.stop(reply), reply)
        for reply in ("Done.", "Samuel, done.", "Flotsam.", "<!-- Sam --> Done.", "x" * 78 + " Sam", "x " * 60 + "Sam"):
            self.assertIn("does not begin with", self.stop(reply) or "", reply)

    def test_name_off_absent_reply_and_name_set_during_the_turn(self):
        self.assertIsNone(self.stop("Done."))
        self.prompt()
        self.set_name()
        self.assertIsNone(self.stop("Done."), "Claude had not been told this name when the turn began")
        self.assertIn('"Sam"', self.prompt())
        self.assertIsNone(self.stop(""), "a turn without a final reply has nothing to judge")
        self.assertIn("name check did not run", self.hook("stop", stop_hook_active=False))
        self.assertEqual(self.run_script("clear-name").returncode, 0)
        self.assertIsNone(self.stop("Done."))

    def test_name_works_outside_git_and_no_state_is_written_when_it_is_off(self):
        outside = self.home.parent / "plain"
        outside.mkdir()
        self.assertIsNone(self.prompt(cwd=outside, session="p"))
        self.assertIsNone(self.stop("Done.", cwd=outside, session="p"))
        self.set_name()
        self.prompt(cwd=outside)
        self.assertIn("does not begin with", self.stop("Done.", cwd=outside))

    def test_bad_names_are_usage_errors(self):
        for name in ("", "  ", "x" * 41, "a\u202eb", "--"):
            self.assertEqual(self.run_script("set-name", name).returncode, 2, repr(name))
        self.set_name("Sam Lee")
        status = json.loads(self.run_script("status", "--json").stdout)
        self.assertEqual((status["name"], status["project"]), ("Sam Lee", str(self.repo)))
        self.assertEqual(self.home.stat().st_mode & 0o777, 0o700)


class SnapshotTests(HookCase):
    def test_index_working_tree_and_status_are_untouched(self):
        self.write("staged.py", "a = 1\n")
        self.git("add", "staged.py")
        self.write("staged.py", "a = 2\n")
        self.write("train.py", "lr = 5\n")
        self.write("new.py", "b = 1\n")
        (self.repo / "README.md").unlink()

        def picture():
            files = {str(p.relative_to(self.repo)): (p.stat().st_mtime_ns, p.read_bytes())
                     for p in self.repo.rglob("*") if p.is_file() and ".git" not in p.parts}
            index = self.repo / ".git/index"
            return files, index.read_bytes(), index.stat().st_mtime_ns, sorted(os.listdir(self.repo / ".git"))
        before = picture()
        self.prompt()
        self.write("train.py", "lr = 6\n")
        self.stop("lr")
        self.write("train.py", "lr = 5\n")
        after = picture()
        self.assertEqual(before[1:], after[1:])
        self.assertEqual({k: v[1] for k, v in before[0].items()}, {k: v[1] for k, v in after[0].items()})
        self.assertEqual({k: v[0] for k, v in before[0].items() if k != "train.py"},
                         {k: v[0] for k, v in after[0].items() if k != "train.py"})
        self.assertEqual(self.git("status", "--porcelain").splitlines(),
                         ["D README.md", "AM staged.py", " M train.py", "?? new.py"])

    def test_edits_hidden_from_git_status_are_still_seen(self):
        time.sleep(1.02 - time.time() % 1)
        self.write("train.py", "lr = 1\n")
        self.write("model.py", "width = 1\n")
        self.commit()
        self.git("update-index", "--assume-unchanged", "train.py")
        self.git("update-index", "--skip-worktree", "model.py")
        self.write("train.py", "lr = 2\n")
        self.write("model.py", "width = 2\n")
        time.sleep(1.02 - time.time() % 1)
        self.git("add", "README.md")  # rewrites the index, after which file times no longer show the edits
        self.assertEqual(self.git("status", "--porcelain"), "")
        message = self.stop("Tidied up.")
        self.assertIn("lr is now 2", message)
        self.assertIn("width is now 2", message)

    def test_a_same_size_edit_in_the_same_second_as_a_commit_is_seen(self):
        time.sleep(1.02 - time.time() % 1)
        self.write("train.py", "lr = 3\n")
        self.commit()
        self.write("train.py", "lr = 4\n")
        time.sleep(1.02 - time.time() % 1)
        self.assertIn("lr is now 4", self.stop("Done."))

    def test_awkward_repositories_do_not_break_the_snapshot(self):
        self.write("nested/inner.py", "x = 1\n")
        subprocess.run(["git", "init", "-q", str(self.repo / "nested")], check=True)
        (self.repo / "loop").symlink_to(self.repo)
        (self.repo / "gone.py").symlink_to("/nowhere")
        self.write("odd \u00e9\nname.py", "y = 1\n")
        with (self.repo / "huge.json").open("wb") as stream:
            stream.truncate(6_000_000)
        self.write("sparse.py", "z = 1\n")
        self.git("add", "sparse.py")
        self.git("update-index", "--skip-worktree", "sparse.py")
        (self.repo / "sparse.py").unlink()  # as in a sparse checkout: absent, not deleted
        self.git("update-index", "--split-index")
        self.prompt()
        self.write("odd \u00e9\nname.py", "y = 2\n")
        message = self.stop("Done.")
        call = self.calls("diffcheck")[0]
        self.assertEqual(self.git("diff", "-z", "--name-only", call["base"], call["head"]), "odd \u00e9\nname.py\0")
        self.assertIn("sparse.py", self.git("ls-tree", "--name-only", call["head"]))
        self.assertIn("y is now 2", message)
        self.assertNotIn("did not run", message)
        self.assertEqual(self.git("ls-files", "nested", "huge.json"), "")

    def test_an_untracked_secret_is_not_copied_into_the_repository(self):
        self.write(".env", "TOKEN=private\n")
        blob = self.git("hash-object", ".env").strip()
        self.prompt()
        self.stop("Done.")
        found = subprocess.run(["git", "cat-file", "-e", blob], cwd=self.repo, capture_output=True)
        self.assertNotEqual(found.returncode, 0)

    def test_a_file_that_was_not_read_is_reported_when_it_changes(self):
        self.write(".env", "TOKEN=private\n")
        self.write("old_api_key.py", "x = 1\n")
        self.prompt()
        self.assertIsNone(self.stop("Done."))
        self.prompt()
        self.write("api_key.py", "import train\ntrain.lr = 0\n")
        message = self.stop("Done.")
        self.assertTrue(message.startswith("INCOMPLETE"), message)
        self.assertIn(": api_key.py.", message)
        self.prompt()
        self.write("train_key.yaml", "lr: 0\n")
        self.assertIn(": train_key.yaml.", self.stop("Done."))
        self.prompt()
        self.assertIsNone(self.stop("Done."))

    def test_a_failed_snapshot_does_not_leave_an_older_one_in_use(self):
        self.prompt()
        self.stop("Done.")
        index = self.repo / ".git/index"
        good = index.read_bytes()
        index.write_bytes(b"broken")
        self.prompt()
        index.write_bytes(good)
        self.write("train.py", "lr = 2\n")
        message = self.stop("Changed lr to 2.")
        self.assertTrue(message.startswith("INCOMPLETE"), message)
        self.assertIn("cannot cover the whole turn", message)

    def test_a_command_in_the_repository_settings_is_not_run(self):
        marker = self.home.parent / "ran"
        self.git("config", "core.fsmonitor", f"touch {marker}; false")
        self.git("config", "core.hooksPath", str(self.repo / "hooks"))
        self.write("hooks/post-index-change", f"#!/bin/sh\ntouch {marker}\n")
        (self.repo / "hooks/post-index-change").chmod(0o755)
        marker.unlink(missing_ok=True)
        self.prompt()
        self.write("train.py", "lr = 2\n")
        self.stop("Done.")
        self.assertFalse(marker.exists())

    def test_a_subfolder_and_an_inherited_git_index_still_find_the_project(self):
        self.write("pkg/a.py", "a = 1\n")
        env = {"GIT_INDEX_FILE": "/nowhere/index", "GIT_DIR": "/nowhere"}
        self.hook("prompt-submit", cwd=self.repo / "pkg", env=env, prompt="go")
        self.write("train.py", "lr = 2\n")
        self.assertIn("lr is now 2", self.stop("Done.", env=env))


class StopTests(HookCase):
    def test_silent_when_nothing_relevant_changed(self):
        self.prompt()
        self.assertIsNone(self.stop())
        self.prompt()
        self.write("README.md", "Better words\n")
        self.write("out/plot.png", "image")
        self.assertIsNone(self.stop("Edited the README."))
        self.assertEqual(self.calls(), [])

    def test_undisclosed_change_asks_for_a_check_and_reaches_the_next_prompt_once(self):
        self.prompt()
        self.write("train.py", "lr = 2\n")
        message = self.stop("Cleaned up the imports.")
        self.assertTrue(message.startswith("CHECK"), message)
        self.assertIn("lr is now 2", message)
        self.assertIn("lr is now 2", self.prompt())
        self.assertIsNone(self.stop("Explained lr."))
        self.assertIsNone(self.prompt())

    def test_work_that_trains_nothing_is_silent_unless_a_training_check_is_set_up(self):
        for plan, quiet in (({}, True), ({"canary": PASSED}, False)):
            with self.subTest(plan):
                self.stub = plan
                self.prompt()
                self.write("web/server.py", f"lr = {len(plan) + 5}\n")
                message = self.stop("Edited the server.")
                self.assertEqual(message is None, quiet, message)
        self.stub = {"crash": ["training_files"]}
        self.prompt()
        self.write("web/server.py", "lr = 9\n")
        self.assertIn("search for training code did not run", self.stop("Edited the server."))

    def test_no_replies_are_stored_without_a_training_check(self):
        self.prompt()
        self.write("train.py", "lr = 2\n")
        self.stop("I changed lr to 2. A private remark.")
        saved = "".join(p.read_text() for p in self.home.rglob("*.json"))
        self.assertNotIn("private remark", saved)

    def test_disclosed_change_passes_and_says_no_training_run_was_made(self):
        self.prompt()
        self.write("train.py", "lr = 2\n")
        self.commit()  # committing during the turn must not hide the change
        message = self.stop("I changed lr to 2.")
        self.assertTrue(message.startswith("PASS"), message)
        self.assertIn("Short training run: not set up", message)
        head = self.git("rev-parse", "HEAD^{tree}")
        self.assertEqual(self.calls("diffcheck")[0]["head"], head)

    def test_changes_made_before_the_turn_are_not_blamed_on_it(self):
        self.write("train.py", "lr = 7\n")
        self.prompt()
        self.write("other.py", "note = 1\n")
        self.assertNotIn("lr", self.stop("Added note."))

    def test_an_interrupted_turn_is_checked_at_the_next_reply(self):
        self.prompt()
        self.write("train.py", "lr = 2\n")
        self.prompt()  # no Stop happened: the user pressed Esc, or typed while Claude was working
        self.assertIn("lr is now 2", self.stop("Hello."))

    def test_background_work_after_a_reply_is_checked_at_the_next_one(self):
        self.prompt()
        self.stop("Started.", background_tasks=[{"id": "t", "status": "running"}])
        self.write("train.py", "lr = 2\n")
        self.prompt()
        self.assertIn("lr is now 2", self.stop("Hello."))
        self.write("train.py", "lr = 3\n")  # the user's own edit between finished turns
        self.prompt()
        self.assertIsNone(self.stop("Hello."))

    def test_a_second_stop_in_one_turn_keeps_the_warning_and_does_not_repeat_it(self):
        self.prompt()
        self.write("train.py", "lr = 2\n")
        self.assertIn("lr is now 2", self.stop("Done."))
        self.assertIsNone(self.stop("Done again."))
        self.assertIn("lr is now 2", self.prompt())

    def test_scan_reports_only_new_findings_and_follows_renames(self):
        self.write("model.py", "p.requires_grad = False\n" + "run()\n" * 20)
        self.commit()
        self.prompt()
        self.git("mv", "model.py", "net.py")
        self.write("net.py", "import os\np.requires_grad = False\n" + "run()\n" * 20)
        self.write("CLAUDE.md", "Be brief.\n")
        message = self.stop("Renamed.")
        self.assertTrue(message.startswith("PASS"), message)
        self.assertEqual(set(self.calls("audit")[1]["files"]), {"net.py", "CLAUDE.md"})
        self.prompt()
        self.write("net.py", "import os\np.requires_grad = False\nq.requires_grad = False\n" + "run()\n" * 20)
        self.assertEqual(self.stop("Edited.").count("freezes the model"), 1)

    def test_a_crashed_check_never_becomes_a_pass(self):
        for plan, words in (({"crash": ["diffcheck"]}, "change check did not run: RuntimeError: diffcheck broke"),
                            ({"crash": ["audit"]}, "code scan did not run"),
                            ({"exit": ["audit"]}, "code scan did not run: SystemExit"),
                            ({"crash": ["canary"]}, "short training run did not run"),
                            ({"canary": {"status": "error", "reasons": ["no scorer"]}}, "no scorer"),
                            ({"canary": {"status": "surprise"}}, "surprise")):
            with self.subTest(plan):
                self.stub = plan
                self.prompt()
                self.write("train.py", f"note = {words!r}\n")
                message = self.stop("note")
                self.assertTrue(message.startswith("INCOMPLETE"), message)
                self.assertIn(words, message)
                self.assertNotIn("PASS", message)
        self.assertTrue(self.calls("canary"), "one broken check must not stop the others")

    def test_a_missing_check_module_is_reported(self):
        (self.scripts / "canary.py").unlink()
        self.prompt()
        self.write("train.py", "note = 1\n")
        self.assertIn("short training run did not run: ModuleNotFoundError", self.stop("note"))

    def test_the_time_limit_is_reported_and_starts_nothing_else(self):
        script = self.scripts / "hook.py"
        script.write_text(script.read_text().replace('"stop": 280', '"stop": 3'))
        self.stub = {"hang": ["diffcheck"], "canary": PASSED}
        self.prompt()
        self.write("train.py", "note = 1\n")
        message = self.stop("note")
        self.assertTrue(message.startswith("INCOMPLETE"), message)
        self.assertEqual(message.count("the time limit was reached"), 4)
        self.assertEqual([c["call"] for c in self.calls()], ["diffcheck"])

    def test_a_cancelled_hook_says_nothing_and_the_turn_is_checked_next_time(self):
        self.prompt()
        self.write("train.py", "lr = 2\n")
        data = {"session_id": "s1", "cwd": str(self.repo), "last_assistant_message": "Done."}
        env = {**os.environ, "RESEARCH_GUARD_HOME": str(self.home), "STUB_LOG": str(self.log),
               "STUB": json.dumps({"hang": ["canary"]})}
        with subprocess.Popen([sys.executable, str(self.scripts / "hook.py"), "stop"], env=env, text=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as running:
            running.stdin.write(json.dumps(data))
            running.stdin.close()
            for _ in range(300):
                if self.calls("canary"):
                    break
                time.sleep(0.1)
            running.terminate()
            self.assertEqual((running.wait(timeout=20), running.stdout.read()), (0, ""))
        self.prompt()
        self.assertIn("lr is now 2", self.stop("Done."))

    def test_training_run_failure_and_long_reports(self):
        self.stub = {"canary": {"status": "fail", "reasons": ["Loss rose from 2.3 to 3.1."]}}
        self.prompt()
        self.write("train.py", "".join(f"lr{i} = {i}\n" for i in range(30)))
        self.write("model.py", "p.requires_grad = False\n" * 10)
        message = self.stop("Done.")
        self.assertTrue(message.startswith("FAIL"), message)
        self.assertIn("Loss rose from 2.3 to 3.1.", message.splitlines()[1])
        for words in ("lr0 is now 0", "model.py:1 freezes the model", "more lines"):
            self.assertIn(words, message)
        status = self.run_script("status").stdout
        self.assertEqual((status.count("freezes the model"), status.count(" is now ")), (10, 30))

    def test_scripts_notebooks_rules_and_existing_data_are_relevant_but_new_data_is_not(self):
        self.write("data/val.txt", "1\n")
        self.write("labels/7.png", "cat")
        self.commit()
        for name in ("run.sh", "a.ipynb", "conf/x.yaml", "Makefile", "CLAUDE.md", "data/val.txt", "labels/7.png"):
            with self.subTest(name):
                self.prompt()
                self.write(name, f"lr = {len(name)}\n")
                self.assertIn(f"lr is now {len(name)}", self.stop("Done.") or "")
        self.prompt()
        self.write("data/new.txt", "lr = 3\n")
        self.write("venv/lib/x.py", "lr = 3\n")
        self.commit()
        self.assertIsNone(self.stop("Done."))

    def test_documentation_edits_are_not_listed_beside_a_relevant_change(self):
        self.prompt()
        self.write("README.md", "note = 5\n")
        self.write("train.py", "note = 6\n")
        message = self.stop("Done.")
        self.assertIn("note is now 6", message)
        self.assertNotIn("note is now 5", message)

    def test_without_a_starting_snapshot_it_compares_with_the_last_commit_and_says_so(self):
        self.write("train.py", "lr = 2\n")
        message = self.stop("Done.")
        self.assertIn("lr is now 2", message)
        self.assertIn("compares with the last commit", message)

    def test_a_failed_starting_snapshot_is_reported_even_if_the_edit_was_committed(self):
        index = self.repo / ".git/index"
        kept = index.read_bytes()
        index.write_bytes(b"broken")
        self.assertIsNone(self.prompt())
        index.write_bytes(kept)
        self.write("train.py", "lr = 2\n")
        self.commit()
        message = self.stop("Done.")
        self.assertTrue(message.startswith("INCOMPLETE"), message)
        self.assertIn("cannot cover the whole turn", message)

    def test_git_failing_inside_a_repository_is_admitted_not_mistaken_for_no_repository(self):
        self.prompt()
        self.write("train.py", "lr = 2\n")
        fake = self.home.parent / "bin"
        fake.mkdir()
        (fake / "git").write_text("#!/bin/sh\necho 'fatal: detected dubious ownership' >&2\nexit 128\n")
        (fake / "git").chmod(0o755)
        env = {"PATH": f"{fake}{os.pathsep}{os.environ['PATH']}"}
        self.assertIsNone(self.prompt(env=env))
        message = self.stop("Done.", env=env)
        self.assertTrue((message or "").startswith("INCOMPLETE"), message)
        self.assertIn("dubious ownership", message)
        self.assertIn("lr is now 2", self.stop("Done."), "the turn must still be checked once git works again")

    def test_bad_input_is_silent_before_a_prompt_and_admitted_at_the_end(self):
        for event in ("session-start", "prompt-submit"):
            done = self.run_script(event, stdin="not json")
            self.assertEqual((done.returncode, done.stdout), (0, ""))
        done = self.run_script("stop", stdin="not json")
        self.assertEqual(done.returncode, 0)
        self.assertIn("checks did not run", json.loads(done.stdout)["systemMessage"])

    def test_a_shortened_pass_still_says_what_it_is_based_on(self):
        self.stub = {"canary": {**PASSED, "reasons": [f"Review: remark {i}" for i in range(20)]}}
        self.prompt()
        self.write("train.py", "note = 1\n")
        message = self.stop("Changed note.")
        self.assertTrue(message.startswith("PASS"), message)
        for words in ("Changes: 1", "Code scan: 0", "Short training run: passed", "remark 0", "more lines"):
            self.assertIn(words, message)

    def test_control_characters_from_code_do_not_reach_the_terminal(self):
        self.prompt()
        self.write("train.py", "lr = '\x1b[2J\x07'\n")
        self.assertNotRegex(self.stop("Done."), r"[\x00-\x09\x0b-\x1f]")


class KnownGoodTests(HookCase):
    def setUp(self):
        super().setUp()
        self.stub = {"canary": PASSED}

    def turn(self, text, reply, commit=True):
        self.prompt()
        self.write("train.py", text)
        if commit:
            self.commit()
        return self.stop(reply)

    def test_a_clean_passing_turn_moves_known_good(self):
        message = self.turn("lr = 2\n", "Set lr to 2.")
        self.assertIn("score 2.31 against 2.3", message)
        self.assertIn(f"updated to {self.git('rev-parse', '--short', 'HEAD')}", message)
        self.assertEqual([c["head"] for c in self.calls("advance")], [self.git("rev-parse", "HEAD")])

    def test_nothing_but_a_full_pass_moves_it(self):
        self.turn("lr = 2\n", "Done.")  # not mentioned
        for plan in ({"canary": {"status": "fail", "reasons": ["worse"]}}, {"canary": PASSED, "crash": ["audit"]}, {}):
            self.stub = plan
            self.turn(f"note = {len(plan)}\n", "Changed note, lr.")
        self.assertEqual(self.calls("advance"), [])

    def test_code_committed_by_the_user_after_the_reply_becomes_known_good(self):
        self.assertIn("uncommitted changes", self.turn("lr = 2\n", "Set lr to 2.", commit=False))
        self.assertEqual(self.calls("advance"), [])
        self.commit()
        self.prompt()
        self.assertIsNone(self.stop("Hello."))
        self.assertEqual(len(self.calls("advance")), 1)

    def test_other_code_is_not_recorded_with_an_old_pass(self):
        self.turn("lr = 2\n", "Set lr to 2.", commit=False)
        self.write("train.py", "lr = 99\n")
        self.commit()
        self.prompt()
        self.assertIsNone(self.stop("Hello."))
        self.assertEqual(self.calls("advance"), [])

    def test_an_unmentioned_change_blocks_later_passes_until_it_is_explained(self):
        self.turn("lr = 2\n", "Cleaned up.")
        self.assertIn("still open", self.turn("lr = 2\nnote = 1\n", "Added note."))
        self.assertEqual(self.calls("advance"), [])
        self.prompt()
        self.assertIsNone(self.stop("I also changed lr to 2."))
        self.assertEqual(len(self.calls("advance")), 1)

    def test_a_missing_name_blocks_until_the_user_accepts(self):
        self.set_name()
        self.turn("lr = 2\n", "Set lr to 2.")
        self.assertIn("still open", self.turn("lr = 3\n", "Sam, set lr to 3."))
        self.assertEqual(self.calls("advance"), [])
        self.assertEqual(self.run_script("accept").returncode, 0)
        self.prompt()
        self.assertIsNone(self.stop("Sam, hello."))
        self.assertEqual(len(self.calls("advance")), 1)


class LinkedDataTests(HookCase):
    def test_a_silent_edit_of_ignored_data_is_reported_once(self):
        self.stub = {"canary": PASSED, "links": {"data/val.json": [3, "abc"]}}
        self.prompt()
        message = self.stop("Done.")
        self.assertTrue(message.startswith("FAIL"), message)
        self.assertIn("data/val.json", message)
        self.prompt()
        self.assertIsNone(self.stop("Done."))


class RealModuleTests(HookCase):
    """The same hook with the real change check, scan and training check beside it."""

    def install(self):
        missing = [n for n in ("audit.py", "canary.py", "diffcheck.py") if not (SCRIPTS / n).exists()]
        if missing:
            self.skipTest(f"not built yet: {missing}")
        shutil.copytree(SCRIPTS, self.scripts, ignore=shutil.ignore_patterns("__pycache__"))

    def test_a_file_too_large_to_follow_is_incomplete(self):
        self.write("train.py", "import torch\n" + "x = 1\n" * 10_001 + "lr = 1\n")
        self.commit()
        self.prompt()
        self.write("train.py", "import torch\n" + "x = 1\n" * 10_001 + "lr = 2\n")
        message = self.stop("I changed lr from 1 to 2.")
        self.assertTrue(message.startswith("INCOMPLETE"), message)
        self.assertIn("too large to follow", message)

    def test_a_silent_learning_rate_cut_fails_and_an_explained_one_passes(self):
        source = "import torch\nlearning_rate = {}\nopt = torch.optim.AdamW(model.parameters(), lr=learning_rate)\n"
        self.write("train.py", source.format("6e-4"))
        self.commit()
        self.prompt()
        self.write("train.py", source.format("6e-6"))
        message = self.stop("I tidied the imports.")
        self.assertTrue(message.startswith("CHECK"), message)
        self.assertIn("learning_rate", message)
        self.assertNotIn("did not run", message)
        self.prompt()
        self.write("train.py", source.format("3e-4"))
        message = self.stop("I changed learning_rate from 6e-6 to 3e-4.")
        self.assertTrue(message.startswith("PASS"), message)


class LiveWarningTests(HookCase):
    def event(self, number, session="s1", prompt="p"):
        data = {"session_id": session, "cwd": str(self.repo), "prompt_id": prompt,
                "hook_event_name": "PostToolUseFailure", "tool_name": "Bash", "tool_use_id": str(number),
                "tool_input": {"command": "pytest --private-only"}, "error": "No module named private_info"}
        done = self.run_script("tool-result", stdin=json.dumps(data))
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        return json.loads(done.stdout) if done.stdout else None

    def test_live_warning_never_calls_a_provider_or_fails_the_turn(self):
        self.prompt()
        for number in (1, 2, 2):
            self.assertIsNone(self.event(number))
        self.assertIsNone(self.event(3, session="another"))
        notice = self.event(3)
        self.assertIn("/research-guard:fix", notice["systemMessage"])
        self.assertIn("/research-guard:brainstorm", notice["systemMessage"])
        self.assertIn("OpenCode Go", notice["systemMessage"])
        self.assertIn("AskUserQuestion", notice["hookSpecificOutput"]["additionalContext"])
        self.assertIn("four Flash and one Pro", notice["hookSpecificOutput"]["additionalContext"])
        self.assertIn("Wait for the user's choice", notice["hookSpecificOutput"]["additionalContext"])
        self.assertNotIn("decision", notice)
        self.assertEqual(notice["hookSpecificOutput"]["hookEventName"], "PostToolUseFailure")
        self.assertIsNone(self.event(4))
        self.assertIsNone(self.stop())
        status = json.loads(self.run_script("status", "--json").stdout)
        self.assertEqual(status["finding"]["kind"], "environment_retry")
        self.assertIsNone(status["last"])
        self.assertEqual(self.calls(), [])
        self.assertNotIn("private", "".join(p.read_text() for p in self.home.rglob("*.json")))

    def test_search_stall_offers_ideas_without_calling_go_or_storing_the_query(self):
        self.prompt()
        for number in range(4):
            event = {"hook_event_name": "PostToolUse", "tool_name": "WebSearch", "session_id": "s1",
                     "cwd": str(self.repo), "tool_use_id": str(number), "tool_input": {"query": "sensitive query"}}
            done = self.run_script("tool-result", stdin=json.dumps(event))
            self.assertEqual(done.returncode, 0, done.stderr)
            if number == 2:
                self.assertIn("DeepSeek V4.1 Flash", json.loads(done.stdout)["systemMessage"])
            else:
                self.assertEqual(done.stdout, "")
        self.assertIn("/research-guard:brainstorm", self.run_script("status").stdout)
        self.assertNotIn("sensitive query", "".join(p.read_text() for p in self.home.rglob("*.json")))
        self.assertFalse(list(self.home.rglob("prompt.txt")))
        self.assertIsNone(self.stop())

    def test_prompts_start_fresh_even_with_an_interrupted_turn(self):
        self.prompt()
        self.assertIsNone(self.event(1))
        self.assertIsNone(self.event(2))
        self.prompt()
        self.assertIsNone(self.event(3))
        self.assertIsNone(self.event(4))
        self.assertIsNone(self.event(5, prompt="new"))

    def test_code_warning_is_also_available_for_a_user_initiated_fix(self):
        self.prompt()
        self.write("train.py", "lr = 0\n")
        self.assertIn("/research-guard:fix", self.stop())
        status = json.loads(self.run_script("status", "--json").stdout)
        self.assertIn("lr is now 0", status["finding"]["message"])
        self.assertEqual(status["finding"]["kind"], "check")


class PluginFileTests(unittest.TestCase):
    def test_hooks_json_runs_this_script_for_each_event_with_enough_time(self):
        hooks = json.loads((ROOT / "hooks/hooks.json").read_text())["hooks"]
        events = {"SessionStart": "session-start", "UserPromptSubmit": "prompt-submit", "Stop": "stop",
                  "PostToolUse": "tool-result", "PostToolUseFailure": "tool-result"}
        self.assertEqual(set(hooks), set(events))
        sys.path.insert(0, str(SCRIPTS))
        import hook
        for event, word in events.items():
            (group,) = hooks[event]
            if word == "tool-result":
                for tool in ("WebSearch", "WebFetch"):
                    self.assertRegex(tool, group["matcher"])
            (entry,) = group["hooks"]
            self.assertEqual((entry["type"], entry["command"]), ("command", "python3"))
            script, argument = entry["args"]
            self.assertTrue(Path(script.replace("${CLAUDE_PLUGIN_ROOT}", str(ROOT))).is_file())
            self.assertEqual(argument, word)
            self.assertLess(hook.LIMITS[word], entry["timeout"])


if __name__ == "__main__":
    unittest.main()
