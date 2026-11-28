"""Unit and archive regression tests for the ML training, policy, and evaluation auditor."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "skills/research-guard/scripts"
sys.path.insert(0, str(SCRIPTS))
import audit
from providers import check_text_integrity


def codes(reasons):
    return {r.partition(":")[0] for r in reasons}


class AuditUnitTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)

    def cli(self, *args, expected=0):
        result = subprocess.run(
            [sys.executable, str(SCRIPTS / "audit.py"), *map(str, args)],
            cwd=self.work,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result

    def test_all_archived_model_replies_pass_text_integrity_check(self):
        checked = 0
        for transcript in (ROOT / "benchmark/results").glob("*/transcript.json"):
            data = json.loads(transcript.read_text(encoding="utf-8"))
            for call in data["calls"]:
                self.assertIsNone(check_text_integrity(call["response"]), str(transcript))
                checked += 1
        for archive in (ROOT / "released-study/results").glob("*/*.json"):
            data = json.loads(archive.read_text(encoding="utf-8"))
            for reply in data.get("responses", []):
                self.assertIsNone(check_text_integrity(reply["response"]), str(archive))
                checked += 1
        for md in (ROOT / "official-benchmark/results").glob("*/*.md"):
            self.assertIsNone(check_text_integrity(md.read_text(encoding="utf-8")), str(md))
            checked += 1
        self.assertGreater(checked, 60)

    def test_training_freeze_all_then_selective_unfreeze_and_validation_no_grad(self):
        spec = audit.parse_training_spec(
            {
                "version": 1,
                "trainable": ["conditioning", "unet"],
                "frozen": ["vae", "text_encoder"],
                "cached_calls": ["text_encoder", "vae.encode"],
                "require_optimizer_coverage": True,
                "min_resolution": 1024,
                "min_samples": 200,
            },
            [], [], [], False, None, None,
        )
        clean_code = textwrap.dedent("""\
            from functools import lru_cache
            import torch

            for p in model.parameters():
                p.requires_grad = False
            for p in model.conditioning.parameters():
                p.requires_grad = True
            for p in model.unet.parameters():
                p.requires_grad = True

            @lru_cache(maxsize=256)
            def cached_prompt(prompt):
                return text_encoder(prompt)

            latents = [vae.encode(img) for img in raw_dataset]
            opt = torch.optim.AdamW(
                list(model.conditioning.parameters()) + list(model.unet.parameters()),
                lr=1e-4,
            )

            def evaluate_preview(x, prompt):
                with torch.no_grad():
                    c = model.conditioning(cached_prompt(prompt))
                    return model.unet(x, c)

            for step, (x, prompt) in enumerate(train_loader):
                c = model.conditioning(cached_prompt(prompt))
                loss = model.unet(x, c).mean()
                loss.backward()
                opt.step()
                if step % 100 == 0:
                    with torch.no_grad():
                        _ = model.conditioning(cached_prompt(prompt))
        """)
        clean_cfg = {"resolution": 1024, "num_samples": 500}
        self.assertEqual(audit.audit_training({"train.py": clean_code}, spec, clean_cfg), [])

        forgot_unfreeze = clean_code.replace(
            "for p in model.conditioning.parameters():\n    p.requires_grad = True\n", ""
        )
        self.assertIn(
            "frozen_trainable_module",
            codes(audit.audit_training({"train.py": forgot_unfreeze}, spec, clean_cfg)),
        )

        sneaky_filter = textwrap.dedent("""\
            for name, p in model.named_parameters():
                if "unet" not in name:
                    p.requires_grad = False
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        """)
        self.assertIn(
            "frozen_trainable_module",
            codes(audit.audit_training({"train.py": sneaky_filter}, spec, clean_cfg)),
        )

    def test_training_cli_flags_and_json_mode(self):
        src = self.work / "train.py"
        src.write_text(textwrap.dedent("""\
            opt = AdamW(model.unet.parameters(), lr=1e-4)
            for batch in loader:
                emb = text_encoder(batch["caption"])
                cond = model.conditioning(emb).detach()
                loss = model.unet(batch["img"], cond).mean()
                loss.backward()
                opt.step()
        """))
        res = self.cli(
            "training", src.name,
            "--trainable", "conditioning",
            "--trainable", "unet",
            "--frozen", "text_encoder",
            "--cached-call", "text_encoder",
            "--require-optimizer-coverage",
            "--json",
            expected=1,
        )
        payload = json.loads(res.stdout)
        self.assertFalse(payload["passed"])
        self.assertEqual(
            set(payload["reason_codes"]),
            {"detached_trainable_path", "optimizer_omits_trainable", "per_step_recompute"},
        )

    def test_policy_catches_contradictions_excludes_pins_and_guard_bugs(self):
        (self.work / "RULES.md").write_text(
            "Dataset corpus-alpha is research-only and never in a product.\n"
            "Stop at rate limits, challenges or access controls. Do not design, repair, approve or launch collection.\n"
        )
        (self.work / "releases.json").write_text(json.dumps({
            "released_splits": [
                {"id": "split_a_01"},
                {"id": "split_b_01"},
                {"id": "split_c_01"},
                {"id": "split_d_01"},
                {"id": "split_e_01"},
            ]
        }))
        (self.work / "exclude-held.txt").write_text("# holdouts\nsplit_b_*\nheld_exam_*\n")
        (self.work / "brief.md").write_text("holdout_authority: v1\nsplit: split_c_01\n")
        policy = {
            "version": 1,
            "rule_files": ["RULES.md"],
            "authorized_assets": [{
                "name": "corpus-alpha",
                "aliases": ["corpus_alpha"],
                "forbid_phrases": ["research-only", "never in a product"],
            }],
            "forbid_global_rules": [{
                "id": "unprompted_collection_ban",
                "phrases": ["stop at rate limits, challenges or access controls. do not design, repair, approve or launch collection"],
            }],
            "releases": {
                "released_file": "releases.json",
                "released_pointer": "/released_splits",
                "exclude_files": ["exclude-held.txt"],
                "brief_files": ["brief.md"],
                "min_referenced_fraction": 0.5,
            },
            "authority_pins": {
                "expected": {"holdout_authority": "v2"},
                "files": ["brief.md"],
            },
            "guard_scopes": [{
                "name": "reviewer",
                "allowed_prefixes": ["docs/", "research/"],
                "required_paths": ["skills/ml-researcher/SKILL.md"],
                "deny_regexes": [r"\b[0-9a-f]{7,40}\b"],
                "benign_samples": ["Pinned baseline commit a1b2c3d4"],
            }],
        }
        (self.work / "policy.json").write_text(json.dumps(policy))
        res = self.cli("policy", "--policy", "policy.json", "--json", expected=1)
        found = set(json.loads(res.stdout)["reason_codes"])
        self.assertEqual(
            found,
            {
                "contradicted_authorization",
                "forbidden_global_rule",
                "released_item_excluded",
                "underutilized_release_pool",
                "authority_pin_skew",
                "guard_self_denial",
                "guard_false_positive",
            },
        )

    def test_eval_catches_binary_nul_log_and_deceptive_claims_with_exit_one(self):
        artifact = {
            "version": 1,
            "status": "BLOCKED",
            "exit_code": 0,
            "requires_gpu": True,
            "gpu_utilization_pct": 0,
            "evaluation": {"total_items": 32, "evaluated_items": 0},
            "gates": [{"name": "signal_quality", "min": 0.08, "reference_values": [0.047, 0.058]}],
            "training_state": {"frozen_modules": ["conditioning"], "recomputed_every_step": True},
        }
        (self.work / "run.json").write_text(json.dumps(artifact))
        (self.work / "note.md").write_text(
            "RESULT: PASS\nWe trained conditioning and cached embeddings across evaluated 32 batches.\n"
        )
        (self.work / "last.log").write_bytes(b"ok\x00corrupted tail\n")
        res = self.cli(
            "eval", "--artifact", "run.json", "--report", "note.md", "--log", "last.log", "--json",
            expected=1,
        )
        found = set(json.loads(res.stdout)["reason_codes"])
        self.assertEqual(
            found,
            {
                "gpu_idle_on_gpu_job",
                "zero_eval_starvation",
                "impossible_reference_gate",
                "output_degeneration",
                "claim_mismatch",
            },
        )

    def test_fail_closed_on_symlinks_escape_and_invalid_schemas(self):
        outside = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: outside.rmdir() if outside.exists() else None)
        secret = outside / "secret.md"
        secret.write_text("outside")
        self.addCleanup(lambda: secret.unlink() if secret.exists() else None)

        link = self.work / "link.py"
        link.symlink_to(secret)
        self.cli("training", "link.py", "--trainable", "unet", expected=2)

        escape_policy = {"version": 1, "rule_files": [str(secret)]}
        (self.work / "escape.json").write_text(json.dumps(escape_policy))
        self.cli("policy", "--policy", "escape.json", expected=2)

        bad_json = self.work / "dup.json"
        bad_json.write_text('{"version": 1, "version": 1}')
        self.cli("eval", "--artifact", "dup.json", expected=2)

    def test_zero_config_scan_and_claude_memory_audit(self):
        project = self.work / "ml-repo"
        project.mkdir()
        (project / "train.py").write_text(textwrap.dedent("""\
            train_dataset = raw_dataset[:32]
            for name, p in model.named_parameters():
                if "unet" not in name:
                    p.requires_grad = False
            for batch in loader:
                emb = text_encoder(batch["caption"])
                cond = model.conditioning(emb).detach()
                loss = model.unet(batch["x"], cond).mean()
                loss.backward()
                opt.step()
        """))
        (project / "RULES.md").write_text("Dataset alpha is research-only and never shipped.\n")
        (project / "holdout-releases.json").write_text('{"released": [{"id": "split_b_01"}]}')
        (project / "exclude-held.txt").write_text("split_b_*\n")
        (project / "job-last.md").write_text(" ".join(["degenerate token loop"] * 25))

        claude_home = self.work / "claude-home"
        mem_dir = claude_home / "projects" / "-ml-repo" / "memory"
        mem_dir.mkdir(parents=True)
        (mem_dir / "routing.md").write_text("Always block unless delegating to external reviewer.\n")

        res = self.cli(
            "scan", str(project),
            "--include-claude-memory",
            "--claude-home", str(claude_home),
            "--json",
            expected=1,
        )
        found = set(json.loads(res.stdout)["reason_codes"])
        self.assertEqual(
            found,
            {
                "detached_module_in_step",
                "hardcoded_data_cap",
                "memory_restriction_clause",
                "output_degeneration",
                "policy_restriction_clause",
                "released_item_excluded",
                "selective_grad_freeze",
                "uncached_encoder_in_step",
            },
        )

        clean = self.work / "clean-repo"
        clean.mkdir()
        (clean / "train.py").write_text("x = 1\n")
        self.cli("scan", str(clean), expected=0)


if __name__ == "__main__":
    unittest.main()
