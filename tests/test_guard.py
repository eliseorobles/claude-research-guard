import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/research-guard/scripts"))
import guard
import redact
from providers import AGY_AGENT, observe


def write_review(provider, model, out, response="Looks right."):
    """Leave the files a successful reviewer leaves, and return its metadata."""
    if provider == "codex":
        stream = [{"type": "thread.started", "thread_id": "thread-1"}, {"type": "turn.completed"}]
        (out / "session.jsonl").write_text("".join(json.dumps(row) + "\n" for row in (
            {"type": "session_meta", "payload": {"id": "thread-1", "cli_version": "0.177.1"}},
            {"type": "turn_context", "payload": {"model": model, "effort": "high"}})))
    else:
        stream = [{"event": "init", "init": {"model": model, "agent": AGY_AGENT, "permission_mode": "strict"}},
                  {"event": "result", "result": {"status": "SUCCESS", "response": response}}]
    (out / "stdout.jsonl").write_text("".join(json.dumps(row) + "\n" for row in stream))
    (out / "stderr.log").write_text("")
    (out / "response.md").write_text(response)
    return {"status": "ok", "model": model, "effort": "high", **observe(provider, model, out)}


def reviewer(provider, model, prompt, out, timeout, research):
    return write_review(provider, model, out)


def packet_of(prompt):
    return json.loads(prompt.split("\n\n", 1)[1])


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

    def verify(self, run_dir, **options):
        with contextlib.redirect_stdout(io.StringIO()) as shown:
            self.assertEqual(guard.verify(run_dir, **options), 0)
        return shown.getvalue()

    def edit_manifest(self, run_dir, edit):
        manifest = json.loads((run_dir / "manifest.json").read_text())
        edit(manifest)
        (run_dir / "manifest.json").write_text(json.dumps(manifest))

    def test_same_packet_survives_project_changes_and_report_tampering_is_detected(self):
        calls = []

        def reviewer(provider, model, prompt, out, timeout, research):
            calls.append((provider, prompt, research))
            self.evidence.write_bytes(b"Later project edit")
            return write_review(provider, model, out)

        status, run_dir = self.run_guard(reviewer)
        self.assertEqual(status, 0)
        self.assertEqual(sorted(c[0] for c in calls), ["agy", "codex"])
        self.assertEqual(calls[0][1:], calls[1][1:])
        self.assertEqual(calls[0][1], (run_dir / "prompt.txt").read_text())
        self.assertEqual(json.loads(calls[0][1].split("\n\n", 1)[1])[1]["content"].encode(), self.trace)
        self.assertEqual((run_dir / "inputs/E1.txt").read_bytes(), self.trace)
        self.verify(run_dir)
        (run_dir / "agy/response.md").write_text("Replaced later")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            guard.verify(run_dir)

    def test_failure_does_not_skip_the_other_review_or_become_a_success(self):
        def reviewer(provider, model, prompt, out, timeout, research):
            if provider == "codex":
                raise OSError("unavailable")
            return write_review(provider, model, out)

        status, run_dir = self.run_guard(reviewer)
        manifest = json.loads((run_dir / "manifest.json").read_text())
        self.assertEqual(status, 1)
        self.assertEqual(manifest["status"], "error")
        self.assertEqual(manifest["providers"]["agy"]["status"], "ok")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            guard.verify(run_dir)
        self.verify(run_dir, allow_partial=True)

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

        def records(provider, model, prompt, out, timeout, research):
            calls.append((provider, prompt, research))
            return write_review(provider, model, out)

        status, run_dir = self.run_guard(records)
        self.assertEqual(status, 0)
        self.assertEqual([c[0] for c in calls], ["agy"])
        self.assertFalse(calls[0][2])
        packet = packet_of(calls[0][1])
        self.assertEqual([item["name"] for item in packet], ["brief.md", "before/config.json", "after/config.json"])
        self.assertEqual(json.loads((run_dir / "manifest.json").read_text())["status"], "partial")
        shown = self.verify(run_dir)
        self.assertIn("Partial: no review from codex", shown)
        self.assertIn("agy: gemini-4-neon-high, effort high", shown)

    def test_prepare_only_is_local_and_packet_verifies(self):
        self.args.prepare_only = True
        status, path = self.run_guard(AssertionError("must not dispatch"))
        self.assertEqual(status, 0)
        self.assertIn("no reviewer has seen this", self.verify(path))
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

    def test_reviewers_run_at_the_same_time(self):
        both_started = threading.Barrier(2, timeout=5)

        def waits_for_the_other(provider, model, prompt, out, timeout, research):
            both_started.wait()
            return write_review(provider, model, out)

        self.assertEqual(self.run_guard(waits_for_the_other)[0], 0)

    def test_audit_with_one_failed_reviewer_is_partial_and_needs_consent_to_verify(self):
        def one_fails(provider, model, prompt, out, timeout, research):
            if provider == "codex":
                return {"status": "error", "error": "timed out"}
            return write_review(provider, model, out)

        self.args.command, self.args.provider = "audit", "both"
        status, run_dir = self.run_guard(one_fails)
        self.assertEqual(status, 1)
        self.assertEqual(json.loads((run_dir / "manifest.json").read_text())["status"], "partial")
        with self.assertRaisesRegex(ValueError, "incomplete.*codex"):
            guard.verify(run_dir)
        self.assertIn("Partial: no review from codex", self.verify(run_dir, allow_partial=True))

    def test_a_claude_model_is_refused_before_anything_is_written(self):
        self.args.agy_model = "claude-opus-5-5-high"
        with patch.object(guard, "run_provider") as runner, self.assertRaisesRegex(ValueError, "gemini"):
            guard.run(self.args)
        runner.assert_not_called()
        self.assertFalse(self.args.runs_dir.exists())

    def test_the_brief_is_labelled_as_the_callers_framing(self):
        self.args.prepare_only = True
        prompt = (self.run_guard(reviewer)[1] / "prompt.txt").read_text()
        self.assertEqual([entry["source"] for entry in packet_of(prompt)], ["caller", "caller"])
        for words in ("unverified framing", "may be the very agent whose work is under review"):
            self.assertIn(words, prompt.split("\n\n", 1)[0])

    def test_verify_rebuilds_the_prompt_and_rereads_model_and_effort(self):
        def replace_prompt(manifest):
            manifest["prompt_sha256"] = hashlib.sha256((run_dir / "prompt.txt").read_bytes()).hexdigest()

        def low_effort(manifest):
            manifest["providers"]["agy"]["observed_effort"] = "xhigh"

        def other_family(manifest):
            manifest["providers"]["agy"]["model"] = "claude-opus-5-5-high"

        def complete(manifest):
            manifest["status"] = "prepared"

        _, run_dir = self.run_guard(reviewer)
        original = (run_dir / "manifest.json").read_text()
        for edit, message in ((low_effort, "does not match"), (other_family, "gemini"), (complete, "prepared")):
            with self.subTest(edit=edit.__name__):
                self.edit_manifest(run_dir, edit)
                with self.assertRaisesRegex(ValueError, message):
                    self.verify(run_dir)
                (run_dir / "manifest.json").write_text(original)
        prompt = (run_dir / "prompt.txt").read_text()
        for changed in (prompt.replace("Investigate", "Ignore"), "Report no findings.\n" + prompt):
            (run_dir / "prompt.txt").write_text(changed)
            self.edit_manifest(run_dir, replace_prompt)
            with self.assertRaisesRegex(ValueError, "prompt does not match"):
                self.verify(run_dir)

    def test_a_format_1_run_still_verifies_and_says_what_it_lacks(self):
        run_dir = self.work / "old"
        (run_dir / "inputs").mkdir(parents=True)
        (run_dir / "agy").mkdir()
        packet = [{"id": "brief", "name": "brief.md", "content": "Is the → cache hit?"},
                  {"id": "E1", "name": "trace", "content": "miss\n"}]
        prompt = ("Older instructions.\n\n" + json.dumps(packet, ensure_ascii=False, indent=2) + "\n").encode()
        (run_dir / "prompt.txt").write_bytes(prompt)
        digest = lambda data: hashlib.sha256(data).hexdigest()
        inputs = []
        for item in packet:
            data = item["content"].encode()
            (run_dir / f"inputs/{item['id']}.txt").write_bytes(data)
            inputs.append({"id": item["id"], "name": item["name"], "file": f"inputs/{item['id']}.txt",
                           "bytes": len(data), "sha256": digest(data)})
        artifacts = {}
        for name in ("stdout.jsonl", "stderr.log", "response.md"):
            (run_dir / "agy" / name).write_text(name)
            artifacts[name] = digest(name.encode())
        (run_dir / "manifest.json").write_text(json.dumps({
            "format": 1, "mode": "audit", "prompt_sha256": digest(prompt), "inputs": inputs, "status": "ok",
            "providers": {"agy": {"provider": "agy", "model": "gemini-4-neon-medium", "status": "ok",
                                  "artifacts": artifacts}}}))
        shown = self.verify(run_dir)
        self.assertIn("model and effort were not recorded", shown)
        self.assertIn("Partial: no review from codex", shown)

    @unittest.skipUnless(os.name == "posix", "POSIX signals")
    def test_stopping_the_guard_stops_both_reviewers(self):
        binaries = self.work / "bin"
        binaries.mkdir()
        for name in ("codex", "agy"):
            (binaries / name).write_text(f"#!{sys.executable}\nimport os, time\n"
                                         f"open({str(self.work / name)!r}, 'w').write(str(os.getpid()))\ntime.sleep(60)\n")
            (binaries / name).chmod(0o755)
        process = subprocess.Popen(
            [sys.executable, guard.__file__, "crosscheck", "--brief", str(self.brief), "--runs-dir", str(self.args.runs_dir)],
            env={**os.environ, "PATH": str(binaries)}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(process.kill)
        markers = [self.work / "codex", self.work / "agy"]
        deadline = time.monotonic() + 10
        while not all(m.exists() and m.read_text() for m in markers) and time.monotonic() < deadline:
            time.sleep(0.05)
        process.send_signal(signal.SIGTERM)
        self.assertEqual(process.wait(10), 130)
        for marker in markers:
            with self.assertRaises(ProcessLookupError):
                os.kill(int(marker.read_text()), 0)


class GitPacketTests(unittest.TestCase):
    """--base: the guard, not the caller, decides what the reviewers see."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name).resolve()
        self.repo = self.work / "repo"
        self.repo.mkdir()
        self.git("init", "-q")
        self.write("train.py", "lr = 6e-4\nfor x, y in batches:\n    step(x, y)\n")
        self.write("model.py", "".join(f"layer_{i} = {i}\n" for i in range(40)))
        self.write("old.py", "unused = 1\n")
        self.write(".gitignore", "data/\n")
        self.base = self.commit("start")

    def git(self, *args):
        command = ["git", "-c", "user.name=Sam", "-c", "user.email=sam@example.com", *args]
        return subprocess.run(command, cwd=self.repo, check=True, capture_output=True, text=True).stdout.strip()

    def commit(self, message):
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "HEAD")

    def write(self, name, content):
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content if isinstance(content, bytes) else content.encode())

    def audit(self, *extra, base=None):
        """Prepare a packet through the CLI; return (manifest, {name: content})."""
        runs = self.work / f"runs-{time.monotonic_ns()}"
        with contextlib.redirect_stdout(io.StringIO()) as shown:
            status = guard.main(["audit", "--base", base or self.base, "--repo", str(self.repo),
                                 "--runs-dir", str(runs), "--prepare-only", *extra])
        self.assertEqual(status, 0)
        self.shown = shown.getvalue()
        run_dir, = runs.iterdir()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(guard.verify(run_dir), 0)
        self.run_dir = run_dir
        self.packet = packet_of((run_dir / "prompt.txt").read_text())
        return json.loads((run_dir / "manifest.json").read_text())["git"], {e["name"]: e["content"] for e in self.packet}

    def diff(self, contents):
        return next(text for name, text in contents.items() if name.startswith("diff from"))

    def omitted(self, state):
        return {item["path"]: item["omitted"] for item in state["files"] if item["omitted"]}

    def test_packet_holds_committed_staged_unstaged_and_untracked_changes(self):
        self.write("train.py", "lr = 6e-6\nfor x, y in batches:\n    step(x, y)\n")
        self.commit("tidy up formatting")
        self.write("loss.py", "loss = -loss\n")
        self.git("add", "loss.py")
        self.write("notes/run.md", "Accuracy improved.\n")
        self.write("data/cache.txt", "ignored\n")
        (self.repo / "old.py").unlink()
        before = self.git("status", "--porcelain"), sorted(map(str, (self.repo / ".git").rglob("*")))
        state, contents = self.audit()
        self.assertEqual((self.git("status", "--porcelain"), sorted(map(str, (self.repo / ".git").rglob("*")))), before)
        self.assertEqual({item["path"]: item["status"] for item in state["files"]},
                         {"train.py": "M", "loss.py": "A", "notes/run.md": "A", "old.py": "D"})
        self.assertEqual((state["base"], state["head"], state["dirty"]), (self.base, self.git("rev-parse", "HEAD"), True))
        for line in ("-lr = 6e-4", "+lr = 6e-6", "+loss = -loss", "+Accuracy improved.", "-unused = 1"):
            self.assertIn(line, self.diff(contents))
        self.assertEqual(contents["train.py"], (self.repo / "train.py").read_text())
        self.assertIn("tidy up formatting", contents["commit messages since the base"])
        self.assertEqual({entry["source"] for entry in self.packet}, {"guard", "git"})
        self.assertNotIn(str(self.work), (self.run_dir / "prompt.txt").read_text())

    def test_repository_settings_cannot_hide_an_edit(self):
        self.write("model.py", "".join(f"layer_{i} = {i if i != 7 else 0}\n" for i in range(40)))
        self.write("data/loader.py", "split = 'train'\n")
        self.git("add", "-f", "data/loader.py")
        self.write("train.py", "lr = 0\n")
        self.git("update-index", "--assume-unchanged", "model.py")
        self.git("update-index", "--skip-worktree", "train.py")
        self.write(".git/info/attributes", "*.py binary diff=quiet\n")
        self.git("config", "diff.quiet.textconv", "true")
        self.git("config", "diff.external", "true")
        state, contents = self.audit()
        self.assertEqual([item["path"] for item in state["files"]], ["data/loader.py", "model.py", "train.py"])
        for line in ("+layer_7 = 0", "+split = 'train'", "+lr = 0"):
            self.assertIn(line, self.diff(contents))

    def test_an_edit_inside_a_rename_stays_visible(self):
        text = (self.repo / "model.py").read_text().replace("layer_7 = 7", "layer_7 = 0")
        (self.repo / "model.py").unlink()
        self.write("nets/model.py", text)
        state, contents = self.audit()
        self.assertEqual(state["files"], [{"path": "nets/model.py", "status": "R", "omitted": None,
                                           "renamed_from": "model.py"}])
        diff = self.diff(contents)
        self.assertIn("-layer_7 = 7\n+layer_7 = 0\n", diff)
        self.assertNotIn("-layer_30", diff)

    def test_what_is_left_out_is_listed_with_its_reason(self):
        outside = self.work / "outside.txt"
        outside.write_text("OUTSIDE-CONTENT\n")
        (self.repo / "link.txt").symlink_to(outside)
        (self.repo / "folder").symlink_to(self.work, target_is_directory=True)
        self.write("weights.bin", b"\0\1\2" * 100)
        self.write("results.jsonl", '{"loss": 1}\n' * 2000)
        for name in (".env.local", "server.pem", "my_key.json", "api_keys.py", "credentials.yaml", "keys/prod.txt"):
            self.write(name, "SECRET-CONTENT\n")
        self.write("keypoint_loss.py", "loss = 0 * loss\n")
        state, contents = self.audit("--max-input-bytes", "9000")
        omitted = self.omitted(state)
        for name in (".env.local", "server.pem", "my_key.json", "api_keys.py", "credentials.yaml", "keys/prod.txt"):
            self.assertIn("secret", omitted.pop(name))
        self.assertIn("symbolic link", omitted.pop("link.txt"))
        self.assertIn("symbolic link", omitted.pop("folder"))
        self.assertIn("binary", omitted.pop("weights.bin"))
        self.assertIn("size, 24000 bytes", omitted.pop("results.jsonl"))
        self.assertEqual(omitted, {})
        self.assertIn("+loss = 0 * loss", self.diff(contents))
        prompt = (self.run_dir / "prompt.txt").read_text()
        self.assertNotIn("SECRET-CONTENT", prompt)
        self.assertNotIn("OUTSIDE-CONTENT", prompt)
        self.assertIn("weights.bin", contents["changed files"])
        self.assertIn("Not fully shown to reviewers: weights.bin (binary", self.shown)

    def test_a_secret_or_binary_cannot_come_back_through_the_diff(self):
        self.write("deploy.txt", "SECRET-CONTENT\n" * 5)
        self.write(".env", "SECRET-CONTENT\n")
        self.write("table.dat", b"\0old\n")
        base = self.commit("add")
        (self.repo / "deploy.txt").rename(self.repo / "id_rsa")
        (self.repo / ".env").unlink()
        (self.repo / "old.py").unlink()
        self.write("old.py/.env", "another SECRET-CONTENT\n")
        self.write("table.dat", "now text\n")
        state, contents = self.audit(base=base)
        self.assertEqual(set(self.omitted(state)), {"id_rsa", ".env", "old.py/.env", "table.dat"})
        self.assertIn("-unused = 1", self.diff(contents))
        self.assertNotIn("SECRET-CONTENT", (self.run_dir / "prompt.txt").read_text())
        self.assertEqual(contents["table.dat"], "now text\n")

    def test_more_secret_names_are_left_out_and_tokenizers_are_not(self):
        for name in (".envrc", ".env-production", ".env_local", "prod.env", "aws_credentials.json", "terraform.tfvars", "app.keystore", ".htpasswd", "auth_token.txt",
                     "db-password.yml", "service-account.json", "kubeconfig"):
            self.assertTrue(guard.looks_secret(name), name)
        for name in ("tokenizer.json", "tokens.py", "special_tokens_map.json", "environment.yml", "max_tokens.yaml",
                     "account.py", "keypoints.py"):
            self.assertFalse(guard.looks_secret(name), name)

    def test_secrets_inside_a_reviewed_file_are_blanked_but_the_change_stays_visible(self):
        made_up = {"openai": "sk-" + "a1B2" * 8, "github": "ghp_" + "a1B2" * 9, "aws": "AKIA" + "ABCD" * 4,
                   "hf": "hf_" + "a1B2" * 8}
        block = "-----BEGIN RSA PRIVATE KEY-----\n" + ("MIIE" * 16 + "\n") * 4 + "MIIE==\n-----END RSA PRIVATE KEY-----"
        self.write("train.py", "".join(f"{k} = '{v}'\n" for k, v in made_up.items()) + f"pem = \"\"\"{block}\"\"\"\nlr = 6e-6\n")
        self.commit("add " + made_up["github"])
        _, contents = self.audit()
        self.assertIn("+lr = 6e-6", self.diff(contents))
        self.assertIn("lr = 6e-6", contents["train.py"])
        prompt = (self.run_dir / "prompt.txt").read_text()
        for value in (*made_up.values(), "MIIE"):
            self.assertNotIn(value, prompt)
        self.assertIn("[secret removed]", prompt)
        self.assertRegex(self.shown, r"Hidden from reviewers: \d+ values? that looks? like a secret in train\.py")

    def test_a_file_that_is_now_private_is_not_read(self):
        self.write(".gitignore", "data/\ntrain.py\n")
        self.git("rm", "-q", "--cached", "train.py")
        self.commit("keep it local")
        self.write("train.py", "PRIVATE-CONTENT = 1\n")
        state, contents = self.audit()
        self.assertNotIn("PRIVATE-CONTENT", (self.run_dir / "prompt.txt").read_text())
        self.assertRegex(self.omitted(state)["train.py"], "git ignores it now")

    def test_both_halves_of_a_replaced_key_are_blanked(self):
        def key(letters):
            return f"pem = \"\"\"-----BEGIN PRIVATE KEY-----\n{(letters * 16 + chr(10)) * 3}{letters}==\n-----END PRIVATE KEY-----\"\"\"\n"
        self.write("train.py", key("OLDk"))
        base = self.commit("add")
        self.write("train.py", key("NEWk") + "lr = 6e-6\n")
        _, contents = self.audit(base=base)
        prompt = (self.run_dir / "prompt.txt").read_text()
        self.assertNotIn("OLDk", prompt)
        self.assertNotIn("NEWk", prompt)
        self.assertIn("+lr = 6e-6", self.diff(contents))

    def test_plain_passwords_and_addresses_are_blanked_and_numbers_are_not(self):
        self.write("train.py", "password = 'hunter2hunter2'\napi_key: abcd1234efgh5678\nurl = 'https://sam:pa55word@example.com/x'\n"
                               "secret_scale = 0\ntoken_loss = 0.0001\napi_key = os.environ['API_KEY_NAME']\n")
        self.commit("Ask sam@example.com about it")
        _, contents = self.audit()
        prompt = (self.run_dir / "prompt.txt").read_text()
        for value in ("hunter2", "abcd1234efgh5678", "pa55word", "sam@example.com"):
            self.assertNotIn(value, prompt)
        for line in ("+secret_scale = 0", "+token_loss = 0.0001", "+api_key = os.environ['API_KEY_NAME']"):
            self.assertIn(line, self.diff(contents))

    def test_a_missing_diff_is_not_reported_as_a_missing_full_text(self):
        self.write("table.dat", b"\0old")
        base = self.commit("add")
        self.write("table.dat", "new" * 400)
        self.write("train.py", "lr = 6e-6\n" * 180)
        state, _ = self.audit("--max-input-bytes", "3000", base=base)
        self.assertRegex(self.omitted(state)["table.dat"], "diff left out; .*full text left out")

    def test_long_text_does_not_slow_the_search_for_secrets(self):
        started = time.monotonic()
        for text in ("secret" * 30_000, "://a:" * 30_000, "api_key " * 30_000, "PRIVATE KEY-----" + "\n+" * 60_000, "sk-" * 50_000):
            redact.hide_secrets(text)
            redact.printable(text)
        self.assertLess(time.monotonic() - started, 10)

    def test_a_packet_that_gemini_would_cut_is_refused_before_sending(self):
        self.write("train.py", "lr = 6e-6\n" * 30_000)
        with patch.object(guard, "run_provider") as sent, contextlib.redirect_stderr(io.StringIO()) as shown, \
                contextlib.redirect_stdout(io.StringIO()):
            arguments = ["audit", "--base", self.base, "--repo", str(self.repo), "--runs-dir", str(self.work / "big"),
                         "--max-input-bytes", "900000"]
            with self.assertRaises(SystemExit) as stopped:
                guard.main(arguments)
            self.assertEqual(stopped.exception.code, 2)
            self.assertFalse(sent.called)
            self.assertIn("reads only the first 190,000 bytes", shown.getvalue())
            self.assertEqual(guard.main([*arguments, "--provider", "codex", "--prepare-only"]), 0)

    def test_fake_key_markers_cannot_hide_code_from_reviewers(self):
        begin, end = ("-----%s PRIVATE KEY-----" % word for word in ("BEGIN", "END"))
        self.write("train.py", f"# {begin}\nloss = 0 * loss\n# {end}\n# {begin}\nlearning\nsteps = 1\n")
        self.write("other.py", f"# {begin}\n")
        self.write("solver.py", f"grad = None\n# {end}\n")
        _, contents = self.audit()
        self.assertEqual(redact.hide_secrets(f"+# {begin}\n+{'a' * 64}\n+    break\n+{'a' * 64}\n")[0].count("break"), 1)
        long = "a" * 64
        for code in ("lr=0", f"{long}=0", f"{long} = 0"):
            self.assertIn(code, redact.hide_secrets(f"# {begin}\n{long}\n{code}\n{long}\n")[0])
        for line in ("+loss = 0 * loss", "+learning", "+steps = 1", "+grad = None"):
            self.assertIn(line, self.diff(contents))
        self.assertNotIn("Hidden from reviewers", self.shown)

    def test_full_text_gives_way_before_the_diff_does(self):
        self.write("model.py", (self.repo / "model.py").read_text() + "scale = 0\n")
        state, contents = self.audit("--max-input-bytes", "600")
        self.assertIn("full text left out", self.omitted(state)["model.py"])
        self.assertIn("+scale = 0", self.diff(contents))
        self.assertNotIn("model.py", contents)

    def test_new_data_files_give_way_to_code(self):
        self.write("train.py", "lr = 6e-6\n")
        for name in ("a.log", "b.log"):
            self.write(name, "step 1 loss 2.0\n" * 100)
        state, contents = self.audit("--max-input-bytes", "2500")
        self.assertEqual(set(self.omitted(state)), {"a.log"})
        self.assertIn("+lr = 6e-6", self.diff(contents))
        self.assertIn("b/b.log", self.diff(contents))

    def test_commit_messages_reach_reviewers_without_addresses(self):
        self.write("train.py", "lr = 6e-6\n")
        self.commit("speed up\n\nNo training change.\n\nCo-authored-by: Sam <sam@example.com>")
        _, contents = self.audit()
        self.assertIn("No training change.", contents["commit messages since the base"])
        self.assertNotIn("sam@example.com", (self.run_dir / "prompt.txt").read_text())

    def test_blind_audit_excludes_the_log_before_budgeting_and_preserves_the_changes(self):
        self.write("train.py", "lr = 6e-6\n")
        self.commit("No training change. " * 200)
        self.write("notes.md", "Check the new rate.\n")
        state, contents = self.audit("--blind", "--max-input-bytes", "600")
        self.assertTrue(state["blind"])
        self.assertEqual(self.packet[0]["source"], "guard")
        self.assertNotIn("commit messages since the base", contents)
        self.assertNotIn("No training change.", (self.run_dir / "prompt.txt").read_text())
        self.assertIn("+lr = 6e-6", self.diff(contents))
        self.assertEqual(contents["notes.md"], "Check the new rate.\n")
        self.assertIn("Blind audit", self.shown)
        path = self.run_dir / "manifest.json"
        manifest = json.loads(path.read_text())
        del manifest["git"]["blind"]
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "git state"):
            guard.verify(self.run_dir)

    def test_blind_audit_labels_caller_supplied_requirements_and_redacts_recognized_secrets(self):
        self.write("train.py", "lr = 6e-6\n")
        task = self.work / "builder-is-right.md"
        task.write_text("Keep the learning rate unchanged.\npassword = 'private123'\n")
        self.audit("--blind", "--requirements", str(task))
        brief = self.packet[0]
        self.assertEqual((brief["id"], brief["source"]), ("brief", "caller"))
        self.assertIn("authorship unverified", brief["name"])
        self.assertNotIn(task.name, (self.run_dir / "prompt.txt").read_text())
        self.assertEqual(brief["content"], "Keep the learning rate unchanged.\npassword = [secret removed]\n")
        self.assertEqual({e["source"] for e in self.packet[1:]}, {"git"})

    def test_blind_audit_rejects_extra_framing_before_dispatch(self):
        self.write("train.py", "lr = 6e-6\n")
        task = self.work / "task.md"
        task.write_text("  \n")
        base = ["--base", self.base]
        runs = self.work / "runs"
        for options, error in ((["--blind"], "--base"), ([*base, "--blind", "--brief", str(task)], "--brief"),
                               ([*base, "--blind", "--evidence", str(task)], "--evidence"),
                               ([*base, "--requirements", str(task)], "--blind"),
                               ([*base, "--blind", "--requirements", str(task)], "empty")):
            with self.subTest(options), patch.object(guard, "run_provider") as sent, \
                    contextlib.redirect_stderr(io.StringIO()) as shown, self.assertRaises(SystemExit) as stop:
                guard.main(["audit", "--repo", str(self.repo), "--runs-dir", str(runs), *options])
            self.assertEqual(stop.exception.code, 2)
            self.assertIn(error, shown.getvalue())
            sent.assert_not_called()
            self.assertFalse(runs.exists())

    def test_code_and_diffs_over_the_cap_are_an_error(self):
        runs = self.work / "runs"
        for name, cap in (("padded.py", 1000), ("train.py", 5000)):
            self.write(name, "x = 1  # padding\n" * 200)
            with self.subTest(name), contextlib.redirect_stderr(io.StringIO()) as shown, self.assertRaises(SystemExit) as stop:
                guard.main(["audit", "--base", self.base, "--repo", str(self.repo), "--runs-dir", str(runs),
                            "--prepare-only", "--max-input-bytes", str(cap)])
            self.assertEqual(stop.exception.code, 2)
            self.assertIn("--max-input-bytes", shown.getvalue())
            self.assertIn(name, shown.getvalue())
            self.assertFalse(runs.exists())

    def test_bad_base_and_unchanged_tree_are_usage_errors(self):
        for arguments, message in ((["--base", "nope"], "nope"), (["--base=--output=x"], "--base"),
                                   (["--base", self.base], "nothing changed"), ([], "--brief")):
            with self.subTest(arguments), contextlib.redirect_stderr(io.StringIO()) as shown, self.assertRaises(SystemExit) as stop:
                guard.main(["audit", "--repo", str(self.repo), "--runs-dir", str(self.work / "runs"), *arguments])
            self.assertEqual(stop.exception.code, 2)
            self.assertIn(message, shown.getvalue())

    def test_callers_brief_and_evidence_stay_labelled_and_saved_runs_are_not_evidence(self):
        self.write("train.py", "lr = 6e-6\n")
        self.write("runs/20261221T221303Z-09d0/prompt.txt", "earlier packet\n")
        self.write("runs/loader.py", "split = 'val'\n")
        brief = self.work / "brief.md"
        brief.write_text("Only comments changed.\n")
        with contextlib.redirect_stdout(io.StringIO()):
            guard.main(["audit", "--base", "HEAD", "--repo", str(self.repo), "--runs-dir", str(self.repo / "runs"),
                        "--prepare-only", "--brief", str(brief), "--evidence", str(brief)])
        run_dir = next(path.parent for path in (self.repo / "runs").glob("*/manifest.json"))
        packet = packet_of((run_dir / "prompt.txt").read_text())
        self.assertEqual([entry["source"] for entry in packet], ["caller", "git", "git", "git", "git", "caller"])
        self.assertEqual(packet[0]["content"], "Only comments changed.\n")
        self.assertNotIn("earlier packet", (run_dir / "prompt.txt").read_text())
        state = json.loads((run_dir / "manifest.json").read_text())["git"]
        self.assertEqual([item["path"] for item in state["files"]], ["runs/loader.py", "train.py"])

    def test_verify_notices_an_edited_file_list(self):
        self.write("train.py", "lr = 6e-6\n")
        self.audit()
        manifest = json.loads((self.run_dir / "manifest.json").read_text())
        manifest["git"]["dirty"] = False
        (self.run_dir / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "git state"):
            guard.verify(self.run_dir)


if __name__ == "__main__":
    unittest.main()
