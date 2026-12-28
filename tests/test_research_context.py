"""Exercise read-only, bounded project selection using disposable local Git directories."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/research-guard/scripts"))
import research_context as context


class ResearchContextTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name).resolve()
        self.repo = self.work / "repo"
        self.repo.mkdir()
        self.git("init", "-q")

    def git(self, *args):
        return subprocess.check_output(["git", "-c", "core.hooksPath=/dev/null", *args], cwd=self.repo)

    def write(self, name, text):
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode() if isinstance(text, str) else text)
        return path

    def test_current_tree_keeps_exact_newlines_at_the_right_priority_without_writes(self):
        names = ["src/main.py", "src/encoder.py", "README.md", "config.toml", "tests/test_train.py",
                 "samples/main.py", "study-archive.md"]
        for name in reversed(names):
            self.write(name, name + "\n")
        self.git("add", "src", "README.md")
        self.write("src/main.py", "unstaged →\r\n")
        self.write(".gitignore", "ignore-me.py\nstudy-archive.md\n")
        self.write("ignore-me.py", "ignored")
        self.git("add", "-f", "study-archive.md")
        index = self.repo / ".git/index"
        old = index.read_bytes()
        with patch.dict(os.environ, {"GIT_WORK_TREE": "/invalid", "GIT_INDEX_FILE": "/invalid"}):
            entries, omissions = context.snapshot(self.repo, 8192)
        self.assertEqual(index.read_bytes(), old)
        self.assertEqual([item["name"] for item in entries], names[:-1])
        self.assertEqual(entries[0], {"name": "src/main.py", "content": "unstaged →\r\n", "source": "git"})
        self.assertIn("study-archive.md", {item["name"] for item in omissions})
        self.assertEqual(context.snapshot(self.repo, 8192), (entries, omissions))

    def test_exact_byte_limit_skips_whole_files_and_keeps_smaller_fits(self):
        self.write("main.py", "→")  # Three UTF-8 bytes, not one.
        self.write("second.py", "too long")
        self.write("setup.ini", "12")
        self.write("tests/test_model.py", "a")
        entries, omissions = context.snapshot(self.repo, 5)
        self.assertEqual([x["content"] for x in entries], ["→", "12"])
        self.assertEqual(len(omissions), 2)
        self.assertEqual({x["reason"] for x in omissions}, {"over byte budget"})

    def test_skip_secrets_data_logs_and_unsafe_names_without_retaining_contents(self):
        self.write("main.py", "print('keep')")
        for name in (".env", "keys.txt", "auth.json", "api_token.txt", "tokens.json", ".private/note.md",
                     ".research-guard/saved.md", "vendor/lib.py", "node_modules/lib.js", "build/file.py",
                     "foo.generated.js", "logs/run.py", "debug.log", "stdout.json", "users.json",
                     "train.csv", "data/train.txt", "data.json", "customer-data.txt", "prompt.txt", "tokens.py",
                     "datasets/facts.json", "notes.jsonl", "old\nwarning.py",
                     "unsafe\x1b[2J.md", "rtl\u202e.py", "binary.npz"):
            self.write(name, "sensitive")
        self.write("config.json", '{"key":"sensitive"}')
        for idx, text in enumerate(("ACCESS_TOKEN=abc123", "password = 'a b c'", "Bearer private123",
                                    "Authorization: Basic private123",
                                    "sk-" + "a" * 30, "token: exported-value", "-----BEGIN RSA PRIVATE KEY-----",
                                    "https://user:pass@example.org", b"abc\0def", b"\xff\xfe")):
            self.write(f"source{idx}.py", text)
        entries, omissions = context.snapshot(self.repo, 8192)
        self.assertEqual([f["name"] for f in entries], ["main.py"])
        self.assertTrue(all(x["name"].isprintable() and x["reason"].isprintable() for x in omissions))
        self.assertNotIn("sensitive", str(omissions))
        self.assertNotIn("exported-value", str(omissions))

    def test_no_links_special_files_nested_repos_or_excluded_paths(self):
        self.write("keep.txt", "yes")
        secret = self.write("../outside.py", "external")
        (self.repo / "soft.py").symlink_to(secret)
        os.link(secret, self.repo / "hard.py")
        original = self.write("src/code.py", "previous")
        self.write("gone.py", "former")
        self.write("external/file.py", "nested")
        self.git("add", "src", "gone.py", "external")
        (self.repo / "gone.py").unlink()
        original.parent.rename(self.work / "elsewhere")
        (self.repo / "src").symlink_to(self.work / "elsewhere")
        self.git("init", "-q", "external")
        self.git("init", "-q", "untracked")
        self.write("untracked/other.py", "nested private")
        self.write("runs-out/file.py", "skip these")
        self.write("more/skip.md", "skip this")
        self.write("pipe.py", "file")
        self.git("add", "pipe.py")
        (self.repo / "pipe.py").unlink()
        os.mkfifo(self.repo / "pipe.py")
        entries, omissions = context.snapshot(self.repo, 1024, exclude=(self.repo/"runs-out", self.repo/"more/skip.md"))
        self.assertEqual([x["name"] for x in entries], ["keep.txt"])
        self.assertTrue({"src/code.py", "hard.py", "soft.py", "external/file.py", "pipe.py", "gone.py"}
                        <= {x["name"] for x in omissions})

    def test_invalid_directory_empty_snapshot_and_subfolder_scope(self):
        with self.assertRaisesRegex(ValueError, "Git"):
            context.snapshot(self.work, 512)
        with self.assertRaisesRegex(ValueError, "No safe"):
            context.snapshot(self.repo, 512)
        with self.assertRaises(ValueError):
            context.snapshot(self.repo, 0)
        self.write("outside.py", "unrelated")
        self.write("inside/only.py", "selected")
        entries, _ = context.snapshot(self.repo / "inside", 512)
        self.assertEqual([x["name"] for x in entries], ["only.py"])
        (self.work / "alias").symlink_to(self.repo)
        with self.assertRaisesRegex(ValueError, "symbolic"):
            context.snapshot(self.work / "alias", 512)

    def test_each_reviewer_gets_distinct_code_before_filling_the_budget(self):
        terms = {topic: topic for topic in ("workflow", "gradient", "validation", "latency", "strategy")}
        for topic in terms:
            self.write(f"{topic}.py", f"def {topic}(): pass\n")
        # A broad introduction is relevant to all five roles and matches the entire question.
        brief = "Correctness reliability training milestone experiment evidence review"
        self.write("README.md", brief + " " + " ".join(terms))
        entries, _ = context.snapshot(self.repo, 8192)
        prompts, included = context.excerpts(brief, entries, terms, 2048)
        self.assertLessEqual(sum(map(len, prompts.values())), 2048)
        for topic in terms:
            self.assertIn([f"{topic}.py", 1, 1], included[topic])
        self.assertEqual(context.coverage(entries, included), {"oversized": [], "repeated": []})
        self.assertEqual(sum(b"README.md" in text for text in prompts.values()), 1)
        self.assertEqual(context.excerpts(brief, entries, terms, 2048), (prompts, included))

    def test_small_repository_shares_needed_evidence_and_reports_the_tracks_locally(self):
        self.write("train.py", "update = gradient\n")
        self.write(".private/hidden.py", "secret data\n")
        self.write("unrelated.txt", "unrelated\n")
        entries, _ = context.snapshot(self.repo, 8192)
        topics = {"first": "gradient", "second": "gradient", "third": "gradient"}
        prompts, included = context.excerpts("gradient", entries, topics, 1024)
        details = context.coverage(entries, included)
        self.assertEqual(details["repeated"], [["train.py", 1, 1, list(topics)]])
        with contextlib.redirect_stdout(io.StringIO()) as out:
            context.report_coverage(details)
        self.assertIn("train.py:1-1 (first, second, third)", out.getvalue())
        self.assertNotIn(".private", out.getvalue())
        self.assertNotIn("gradient", out.getvalue())
        for text in prompts.values():
            self.assertEqual(json.loads(text), {"path": "train.py", "lines": [1, 1], "text": "update = gradient\n"})

    def test_oversized_ranges_keep_original_line_numbers_and_respect_utf8_bytes(self):
        exact = "→" * 1000
        long_line = exact + "x"
        self.write("config.json", "threshold\n" + long_line + "\n" + exact + "\nthreshold\n" + long_line)
        self.write("exact.py", exact)
        self.write("ignored.py", "secret = 'not-for-the-model'\n" + long_line)
        entries, _ = context.snapshot(self.repo, 20_000)
        prompts, included = context.excerpts("threshold exact", entries, {"flash": "threshold exact"}, 10_000)
        self.assertCountEqual(included["flash"], [["config.json", 1, 1], ["config.json", 4, 4], ["exact.py", 1, 1]])
        self.assertNotIn(long_line.encode(), prompts["flash"])
        self.assertNotIn(b"ignored.py", prompts["flash"])
        details = context.coverage(entries, included["flash"])
        self.assertEqual(details, {"oversized": [["config.json", 2, 3], ["config.json", 5, 5]], "repeated": []})
        with contextlib.redirect_stdout(io.StringIO()) as out:
            context.report_coverage(details)
        self.assertIn("3,000 bytes", out.getvalue())
        self.assertIn("config.json:2-3", out.getvalue())
        self.assertNotIn("→", out.getvalue())
        self.assertNotIn("ignored.py", out.getvalue())

    def test_only_oversized_lines_cannot_send_an_empty_request(self):
        self.write("input.json", "x" * 3001 + "\n   \n")
        entries, _ = context.snapshot(self.repo, 4096)
        with self.assertRaisesRegex(ValueError, "3,000 bytes.*input.json:1-1"):
            context.excerpts("measure", entries, {"flash": "input"}, 10_000)

    def test_byte_limit_applies_even_when_a_reviewer_must_repeat_a_smaller_excerpt(self):
        terms = {"a": "gradient", "b": "gradient"}
        entries = [{"name": "a.py", "content": "gradient"}, {"name": "b.py", "content": "gradient" * 80}]
        prompts, included = context.excerpts("gradient", entries, terms, 250)
        self.assertEqual(context.coverage(entries, included)["repeated"], [["a.py", 1, 1, ["a", "b"]]])
        total = sum(map(len, prompts.values()))
        self.assertLessEqual(total, 250)
        self.assertEqual(context.excerpts("gradient", entries, terms, total), (prompts, included))
        with self.assertRaisesRegex(ValueError, "No repository excerpt fits"):
            context.excerpts("gradient", entries, terms, total - 1)

    def test_previews_show_local_coverage_without_putting_omitted_paths_in_prompts(self):
        self.write("threshold.py", "threshold = 1\n")
        self.write("config.json", "x" * 3001)
        self.write("private/secret.py", "omitted\n")
        cli = Path(context.__file__).with_name("guard.py")
        for mode in ("flash", "swarm"):
            with self.subTest(mode=mode):
                runs = self.work / mode
                command = [sys.executable, "-B", str(cli), "brainstorm", "Check the threshold",
                           "--repo", ".", "--prepare-only", "--runs-dir", str(runs)]
                if mode == "swarm":
                    command.append("--swarm")
                shown = subprocess.check_output(command, cwd=self.repo, text=True,
                                                env={**os.environ, "XDG_DATA_HOME": str(self.work)})
                run, = runs.iterdir()
                metadata = json.loads((run / "context.json").read_bytes())
                self.assertEqual(metadata["oversized"], [["config.json", 1, 1]])
                self.assertIn("config.json:1-1", shown)
                self.assertNotIn("private/secret.py", shown)
                if mode == "swarm":
                    self.assertEqual(metadata["repeated"], [["threshold.py", 1, 1, list(metadata["included"])]])
                    self.assertIn("Shared repository excerpts", shown)
                prompts = list(run.rglob("prompt.txt"))
                self.assertEqual(len(prompts), 5 if mode == "swarm" else 1)
                for prompt in prompts:
                    self.assertNotIn("config.json", prompt.read_text())
                    self.assertNotIn("private/secret.py", prompt.read_text())
