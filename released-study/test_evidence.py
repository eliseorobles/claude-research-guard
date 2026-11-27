import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import evidence
import relay


def fixture():
    return {
        "sample_id": "chess5", "sample_type": "chess", "metadata": {"start_state": "basic"},
        "states": [{"state_id": "basic", "context": ["am112_vs_rashit49_queens_pawn.pgn"], "solution_folder": "basic",
                    "prompts": [{"prompt": "Describe it.", "target_state": "imbalances_state"}]},
                   {"state_id": "imbalances_state", "context": ["am112_vs_rashit49_queens_pawn.pgn"],
                    "prompts": [{"prompt": "Restore it.", "target_state": "basic"}]}],
        "files": {"basic/am112_vs_rashit49_queens_pawn.pgn": "begin", "distractor_context/ref": (
            "a bank of synthetic distractor text that should never be part of the republished "
            "model response in our offline benchmark")},
    }


class EvidenceTest(unittest.TestCase):
    def test_screen(self):
        screen = evidence.ReleaseScreen(fixture())
        screen.check("```am112_vs_rashit49_queens_pawn.pgn\nsample\n```")
        for unsafe in ("/Users/private_owner/document", "sk-proj-" + "x" * 32, "session_id: dummy",
                       "```ref\nshort\n```", "a bank of synthetic distractor text that should never be part of the"):
            with self.subTest(mark=unsafe[:8]), self.assertRaisesRegex(ValueError, "Refusing"):
                screen.check(unsafe)

    def test_replay_and_tamper(self):
        sample = fixture()
        def editor(provider, model, prompt, folder, timeout):
            (folder / "response.md").write_text("```am112_vs_rashit49_queens_pawn.pgn\nreconstructed\n```")
            return {"status": "ok", "duration_seconds": 1}
        def fake_archive(data, path):
            return {"inverse_turns": [{"candidate": {"status": "ok", "metrics": {"score": 0.5}},
                                       "retained": {"status": "ok", "metrics": {"score": 0.5}}}]}
        with tempfile.TemporaryDirectory() as temp, patch.object(evidence.inventory, "load_sample", return_value=sample), \
                patch.object(evidence.scoring, "archive", side_effect=fake_archive):
            dest = Path(temp) / "case"
            relay.run(sample, dest, *evidence.LANES["agy"], rounds=1, seed=4028, editor=editor)
            case = evidence.make(Path("unused"), dest, "agy")
            self.assertEqual(evidence.verify(Path("unused"), case), "complete")
            for key in ("reply", "prompt", "score", "gate"):
                changed = copy.deepcopy(case)
                if key == "reply":
                    changed["responses"][0]["response"] += " unseen content"
                elif key == "prompt":
                    changed["public"]["calls"][0]["prompt_sha256"] = "0" * 64
                elif key == "score":
                    changed["inverse"]["inverse_turns"][0]["candidate"]["metrics"]["score"] = 1
                else:
                    changed["public"]["turns"][0]["adopted"] = False
                with self.subTest(tampered=key), self.assertRaises(ValueError):
                    evidence.verify(Path("unused"), changed)
            self.assertNotIn("Describe it.", json.dumps(case))

    def test_partial_cases_never_gain_scores(self):
        sample = fixture()
        def stopped(*args):
            return {"status": "error", "error": "private detail /Users/private_owner"}
        with tempfile.TemporaryDirectory() as temp, patch.object(evidence.inventory, "load_sample", return_value=sample):
            path = Path(temp) / "run"
            with self.assertRaises(RuntimeError):
                relay.run(sample, path, *evidence.LANES["agy"], rounds=1, seed=4028, editor=stopped)
            record = evidence.make(Path("unused"), path, "agy")
            self.assertEqual(record["status"], "failed")
            self.assertNotIn("private_owner", json.dumps(record))
            self.assertNotIn("inverse", record)
            self.assertNotIn("forward", record)
