import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "skills/research-guard/scripts/preserve.py"


class PreserveTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.spec = self.root / "spec.json"

    def cli(self, *args, status=0, cwd=None):
        result = subprocess.run([sys.executable, str(SCRIPT), *args], cwd=cwd or self.root,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, status, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def test_document_edit_preserves_unrelated_subtree(self):
        lock = self.root / "reference.bin"
        lock.write_bytes(b"A\x00B\n")
        self.spec.write_text('{"title":"old","a/b":{"~items":[0,{"b":2,"a":1.00}]}}')
        pointer = "/a~1b/~0items/1"
        self.cli("snapshot", "baseline", "reference.bin", "--json-value", "spec.json", pointer)
        self.spec.write_text('{"a/b": {"~items": [3, {"a":1,"b":2.0}]}, "title":"new"}')
        self.cli("check", "baseline")
        self.spec.write_text('{"title":"new","a/b":{"~items":[3,{"a":1}]}}')
        self.assertIn("CHANGED", self.cli("check", "baseline", status=1))
        self.spec.write_text('{"a/b":{"~items":[3]},"title":"new"}')
        lock.unlink()
        errors = self.cli("check", "baseline", status=1)
        self.assertIn("MISSING VALUE", errors)
        self.assertIn("DELETED", errors)
        lock.write_bytes(b"A\x00B\n")
        self.spec.write_text('{"a/b":{"~items":[3,{"b":2,"a":1}]}}')
        self.cli("check", "baseline")

    def test_precision_and_invalid_json_are_detected(self):
        self.spec.write_text('{"p":1.0000000000000000000001}')
        self.cli("snapshot", "baseline", "--json-value", "spec.json", "")
        self.spec.write_text('{"p":1.0000000000000000000002}')
        self.assertIn("CHANGED", self.cli("check", "baseline", status=1))
        for content in ('{"p":1,"p":2}', '{"p":NaN}', '{"p":'):
            self.spec.write_text(content)
            self.assertIn("INVALID", self.cli("check", "baseline", status=1))

    def test_incomplete_snapshot_and_existing_baseline(self):
        self.spec.write_text('{"a":1}')
        for pointer in ("malformed", "/~2", "/missing"):
            self.cli("snapshot", "baseline", "spec.json", "--json-value", "spec.json",
                     pointer, status=2)
            self.assertFalse((self.root / "baseline").exists())
        self.cli("snapshot", "baseline", status=2)
        self.cli("snapshot", "baseline", "spec.json", "spec.json")
        saved = (self.root / "baseline").read_bytes()
        self.assertEqual(len(json.loads(saved)["entries"]), 1)
        self.spec.write_text("updated")
        self.cli("snapshot", "baseline", "spec.json", status=2)
        self.assertEqual((self.root / "baseline").read_bytes(), saved)
        self.assertIn("CHANGED", self.cli("check", "baseline", status=1))

    def test_manifest_and_scope_validation(self):
        self.spec.write_text("same")
        self.cli("snapshot", "baseline", "../spec.json", status=2)
        self.cli("snapshot", "baseline", "spec.json")
        other = self.root / "other"
        other.mkdir()
        (other / "spec.json").write_text("same")
        self.cli("check", str(self.root / "baseline"), cwd=other, status=2)
        self.spec.unlink()
        self.spec.symlink_to(other / "spec.json")
        self.assertIn("INVALID", self.cli("check", "baseline", status=1))
        (self.root / "baseline").write_text('{"version":1, "entries":[]}')
        self.cli("check", "baseline", status=2)


if __name__ == "__main__":
    unittest.main()
