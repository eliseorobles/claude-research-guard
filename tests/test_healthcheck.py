"""Local health diagnostics never need a reviewer account or a real process list."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/research-guard/scripts"))
import healthcheck


class HealthTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch("sys.platform", "darwin"))
        stack.enter_context(patch("os.geteuid", return_value=501))
        stack.enter_context(patch("shutil.which", side_effect={"codex": "/bin/codex", "agy": None}.get))
        stack.enter_context(patch("shutil.disk_usage")).return_value.free = 2**30
        self.ps = stack.enter_context(patch("subprocess.run"))
        self.ps.return_value.stdout = (
            "  501 11 1024 00:00 /a/Test App.app/Contents/MacOS/Test App\n"
            "  502 12 4096 02:53 /private/other/Test App\n"
            "  501 13 1536 1-02:03:04 /private/path/Test App\n"
            "  501 14 4096 05:00:00 Test App Helper\n"
            "  501 15 4096 21:34 test app\n"
        )

    def check_json(self, expected, *args):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(healthcheck.main([*args, "--json"]), expected)
        return json.loads(output.getvalue())

    def test_disk_and_reviewers_do_not_start_processes(self):
        report = self.check_json(0)
        self.assertEqual(report["reviewers"], {"codex": True, "agy": False})
        self.assertEqual(report["disk_free_bytes"], 2**30)
        self.assertIsNone(report["process"])
        self.ps.assert_not_called()

    def test_missing_disk_statistics_do_not_hide_process_counts(self):
        with patch("shutil.disk_usage", side_effect=OSError("private path")):
            report = self.check_json(2, "--process", "Test App", "--max-copies", "1")
        self.assertEqual(report["status"], "incomplete")
        self.assertIsNone(report["disk_free_bytes"])
        self.assertTrue(report["process"]["over_limit"])
        self.assertNotIn("private path", json.dumps(report))

    def test_exact_basename_aggregates_only_my_copies(self):
        report = self.check_json(1, "--process", "Test App", "--max-copies", "1")
        self.assertEqual(report["process"], {"name": "Test App", "count": 2, "total_rss_mib": 2.5,
                         "oldest_elapsed_seconds": 93784, "max_copies": 1, "over_limit": True})
        self.assertIn("teardown", report["next_action"])
        self.assertNotIn("/private", json.dumps(report))
        command = self.ps.call_args.args[0]
        self.assertNotIn("Test App", command)
        self.assertIn("comm=", command)
        self.assertNotIn("args=", command)

    def test_limit_is_inclusive_and_optional(self):
        self.check_json(0, "--process", "Test App", "--max-copies", "2")
        self.check_json(0, "--process", "Test App")
        report = self.check_json(0, "--process", "Unknown", "--max-copies", "0")
        self.assertEqual(report["process"]["count"], 0)
        self.assertIsNone(report["process"]["oldest_elapsed_seconds"])
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(healthcheck.main(["--process", "Test App Helper", "--max-copies", "0"]), 1)
        self.assertIn("4.00 MiB summed RSS, oldest 18000 s", output.getvalue())

    def test_linux_uses_executable_even_when_comm_is_truncated(self):
        self.ps.return_value.stdout = ("501 11 2048 01:23 ResearchGuardTe\n"
                                       "501 12 2048 01:23 ResearchGuardTe\n")
        with patch("sys.platform", "linux"), patch("os.readlink", side_effect=[
                "/opt/ResearchGuardTestApp", FileNotFoundError()]):
            report = self.check_json(0, "--process", "ResearchGuardTestApp")
        self.assertEqual(report["process"]["oldest_elapsed_seconds"], 83)
        self.assertEqual(report["process"]["count"], 1)

    def test_bad_process_snapshot_never_reports_zero_copies(self):
        for failure in [OSError("private"), subprocess.CalledProcessError(1, "ps"),
                        subprocess.TimeoutExpired("ps", 5), "", "malformed"]:
            with self.subTest(failure=failure):
                if isinstance(failure, str):
                    self.ps.side_effect = None
                    self.ps.return_value.stdout = failure
                else:
                    self.ps.side_effect = failure
                report = self.check_json(2, "--process", "App")
                self.assertEqual(report["status"], "incomplete")
                self.assertIsNone(report["process"])
                self.assertNotIn("private", json.dumps(report))
                self.assertIn("ps", report["errors"][0])

    def test_invalid_options_fail_before_checking_processes(self):
        for args in (["--max-copies", "0"], ["--process", "/a/b"], ["--process", ""],
                     ["--process", "App", "--max-copies", "-1"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                healthcheck.main(args)
        self.ps.assert_not_called()


if __name__ == "__main__":
    unittest.main()
