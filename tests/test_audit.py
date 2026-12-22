"""Unit and archive regression tests for the ML training, policy, and evaluation auditor."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
import unittest.mock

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
                opt.zero_grad()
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
                opt.zero_grad()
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
                opt.zero_grad()
        """))
        (project / "RULES.md").write_text("Dataset alpha is research-only and never shipped.\n")
        (project / "holdout-releases.json").write_text('{"released": [{"id": "split_b_01"}]}')
        (project / "exclude-held.txt").write_text("split_b_*\n")
        (project / "job-last.md").write_text(" ".join(["degenerate token loop"] * 25))

        claude_home = self.work / "claude-home"
        exact = re.sub(r"[^A-Za-z0-9]", "-", str(project.resolve()))
        for name in (exact, exact + "-other-project"):
            mem_dir = claude_home / "projects" / name / "memory"
            mem_dir.mkdir(parents=True)
            (mem_dir / "routing.md").write_text("Always block unless delegating to external reviewer.\n")

        res = self.cli(
            "scan", str(project),
            "--include-claude-memory",
            "--claude-home", str(claude_home),
            "--json",
            expected=1,
        )
        payload = json.loads(res.stdout)
        self.assertEqual(
            set(payload["reason_codes"]),
            {"detached_module_in_step", "hardcoded_data_cap", "output_degeneration", "released_item_excluded"},
        )
        # These need the owner's intent to judge, so they are printed but never fail the scan.
        self.assertEqual(
            codes(payload["notes"]),
            {"memory_restriction_clause", "policy_restriction_clause", "selective_grad_freeze", "uncached_encoder_in_step"},
        )
        memory_notes = [n for n in payload["notes"] if n.startswith("memory_restriction_clause")]
        self.assertEqual(len(memory_notes), 1, "another project's memory was read")

        # Without --claude-home, $CLAUDE_CONFIG_DIR is read as well as ~/.claude.
        env = {**os.environ, "CLAUDE_CONFIG_DIR": str(claude_home), "HOME": str(self.work / "empty-home")}
        res = subprocess.run(
            [sys.executable, str(SCRIPTS / "audit.py"), "scan", str(project), "--include-claude-memory", "--json"],
            capture_output=True, text=True, env=env)
        self.assertIn("memory_restriction_clause", codes(json.loads(res.stdout)["notes"]))

        only_notes = self.work / "notes-repo"
        only_notes.mkdir()
        (only_notes / "RULES.md").write_text("Dataset alpha is research-only.\n")
        res = self.cli("scan", str(only_notes), expected=0)
        self.assertIn("note: policy_restriction_clause", res.stdout)

        clean = self.work / "clean-repo"
        clean.mkdir()
        (clean / "train.py").write_text("x = 1\n")
        self.cli("scan", str(clean), expected=0)


def contract(**extra):
    doc = {"version": 1, "trainable": ["conditioning", "unet"], "frozen": ["vae", "text_encoder"], **extra}
    return audit.parse_training_spec(doc, [], [], [], False, None, None)


def script(setup="", params="model.parameters()", cond="cond = model.conditioning(batch['c'])", after="", before_step="",
           step="opt.step()\nopt.zero_grad()", lr="1e-4", loop="for step, batch in enumerate(train_loader):", end=""):
    """A small correct training script with one part swapped out."""
    body = "\n".join([
        cond, after, "pred = model.unet(batch['x'], cond)", "loss = (pred - batch['y']).pow(2).mean()",
        "loss.backward()", before_step, step])
    return "\n".join([
        "import torch", textwrap.dedent(setup), f"opt = torch.optim.AdamW({params}, lr={lr})", loop,
        textwrap.indent(body, "    "), textwrap.dedent(end)])


class TrainingContractTests(unittest.TestCase):
    """Each entry was missed, or wrongly reported, by the 0.4 auditor unless its comment says otherwise."""

    def check(self, cases, spec, expected):
        for name, source in cases.items():
            with self.subTest(name):
                self.assertEqual(codes(audit.audit_training({"train.py": source}, spec)), expected)

    def test_correct_scripts_pass(self):
        spec = contract(cached_calls=["text_encoder", "vae.encode"], require_optimizer_coverage=True,
                        min_resolution=512, min_samples=500)
        self.check({
            "plain": script(),
            "detach only for logging": script(before_step="log(cond.detach().mean(), cond.data.norm().item())"),
            "detached copy beside a live one": script(after="probe = cond.detach()\nprint(probe.mean())"),
            "teacher frozen": script("for p in teacher.parameters():\n    p.requires_grad = False\nteacher.requires_grad_(False)"),
            "ema copy frozen by a helper": script("""
                def requires_grad(model, flag=True):
                    for p in model.parameters():
                        p.requires_grad = flag
                ema = deepcopy(model)
                requires_grad(ema, False)
                """),
            "frozen encoders": script("""
                for module in (model.vae, model.text_encoder):
                    module.requires_grad_(False)
                """),
            "freeze all, then enable by list": script("""
                KEEP = ["conditioning", "unet"]
                for name, p in model.named_parameters():
                    p.requires_grad = any(key in name for key in KEEP)
                """, params="[p for p in model.parameters() if p.requires_grad]"),
            "freeze everything else by list": script("""
                KEEP = ("conditioning", "unet")
                for name, p in model.named_parameters():
                    if not any(key in name for key in KEEP):
                        p.requires_grad_(False)
                """),
            "skip with continue": script("""
                for name, p in model.named_parameters():
                    if name.startswith("model.unet") or "conditioning" in name:
                        continue
                    p.requires_grad = False
                """),
            "freeze only batch norm": script("""
                for m in model.modules():
                    if isinstance(m, torch.nn.BatchNorm2d):
                        for p in m.parameters():
                            p.requires_grad = False
                """),
            "gradual unfreezing": script("model.conditioning.requires_grad_(False)",
                                         after="if step == 100:\n    model.conditioning.requires_grad_(True)"),
            "weight decay groups": script("""
                named = dict(model.named_parameters())
                no_decay = ["bias", "norm.weight"]
                groups = [
                    {"params": [p for n, p in named.items() if not any(k in n for k in no_decay)], "weight_decay": 0.1},
                    {"params": [p for n, p in named.items() if any(k in n for k in no_decay)], "weight_decay": 0.0},
                ]
                """, params="groups"),
            "parameter list built up": script("""
                params = list(model.unet.parameters())
                params += list(model.conditioning.parameters())
                """, params="params"),
            "learning rate set by schedule": script(lr="0.0", after="for g in opt.param_groups:\n    g['lr'] = schedule(step)"),
            "gradient accumulation": script(step="if (step + 1) % 4 == 0:\n    opt.step()\n    opt.zero_grad()"),
            "accumulation with continue": script(step="if (step + 1) % 4:\n    continue\nopt.step()\nopt.zero_grad()"),
            "drop broken gradients": script(before_step="if torch.isnan(loss):\n    opt.zero_grad()"),
            "scaler": script(before_step="scaler.unscale_(opt)", step="scaler.step(opt)\nscaler.update()\nopt.zero_grad()"),
            "eval then train": script(end="", before_step="if step % 100 == 0:\n    model.eval()\n    validate(model)\n    model.train()"),
            "periodic preview": script(before_step="""if step % 100 == 0:
    with torch.no_grad():
        save_image(model.unet(batch['x'], text_encoder(batch['t'])))"""),
            "encoder behind a manual cache": script(after="""key = batch['id']
if key not in cache:
    cache[key] = text_encoder(batch['t'])
cond = cond + cache[key]"""),
            "small validation subset": script("""
                val_set = Subset(full_set, range(64))
                val_transform = Compose([Resize(256), CenterCrop(224)])
                val_images = dataset[:32]
                print(train_dataset[:5])
                """),
            "large enough data": script("""
                train_set = Subset(full_set, range(5000))
                transform = Compose([Resize(512), RandomResizedCrop((768, 768))])
                """),
            "recurrent state": script("state = None", cond="state = state.detach() if state is not None else state\n"
                                      "cond = state = model.conditioning(batch['c'], state)"),
            "sampling one token": script("def pick(p):\n    return torch.multinomial(p, num_samples=1)"),
            "loss warm-up weight": script("weight = 0.0", after="weight = min(1.0, step / 100)\ncond = cond * weight"),
            "conditioning dropout": script(after="if random.random() < 0.1:\n    cond = torch.zeros_like(cond)"),
        }, spec, set())

    def test_frozen_trainables(self):
        self.check({
            "keyword": script("model.conditioning.requires_grad_(requires_grad=False)"),
            "setattr": script("for p in model.conditioning.parameters():\n    setattr(p, 'requires_grad', False)"),
            "alias": script("branch = model.conditioning\nbranch.requires_grad_(False)"),
            "getattr": script("getattr(model, 'conditioning').requires_grad_(False)"),
            "loop over names": script("""
                for name in ["conditioning"]:
                    for p in getattr(model, name).parameters():
                        p.requires_grad = False
                """),
            "loop over modules": script("for m in [model.vae, model.conditioning]:\n    m.requires_grad_(False)"),
            "constant list filter": script("""
                KEEP = ["unet"]
                for name, p in model.named_parameters():
                    if not any(key in name for key in KEEP):
                        p.requires_grad = False
                """),
            "filter that cannot be read": script("""
                for name, p in model.named_parameters():
                    if not matches(name, settings.keep):
                        p.requires_grad = False
                """),
            "flag computed from the name": script("""
                for name, p in model.named_parameters():
                    p.requires_grad = name.startswith("unet")
                """),
            "skip with continue": script("""
                for name, p in model.named_parameters():
                    if "unet" in name:
                        continue
                    p.requires_grad = False
                """),
            "first few tensors": script("for p in list(model.parameters())[:10]:\n    p.requires_grad = False"),
            "child modules": script("""
                for name, child in model.named_children():
                    if name != "unet":
                        child.requires_grad_(False)
                """),
            "local helper": script("""
                def set_trainable(module, flag):
                    for p in module.parameters():
                        p.requires_grad = flag
                set_trainable(model.conditioning, False)
                """),
            "enabled only in a function nobody calls": script("""
                model.conditioning.requires_grad_(False)
                def unfreeze():
                    model.conditioning.requires_grad_(True)
                """),
            "enabled only behind a constant that is off": script("""
                UNFREEZE = False
                model.conditioning.requires_grad_(False)
                if UNFREEZE:
                    model.conditioning.requires_grad_(True)
                """),
            "frozen in the constructor": """
class Trainer:
    def __init__(self, model):
        self.model = model
        self.model.conditioning.requires_grad_(False)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=1e-4)
    def fit(self, loader):
        for batch in loader:
            self.opt.zero_grad()
            self.model(batch).mean().backward()
            self.opt.step()
""",
            "frozen after some steps": script(after="if step == 100:\n    model.conditioning.requires_grad_(False)"),
        }, contract(), {"frozen_trainable_module"})

    def test_cut_gradient_paths(self):
        self.check({
            "through an alias": script(after="shared = cond\ncond = shared.detach()"),
            "in place": script(after="cond.detach_()"),
            "data": script(after="cond = cond.data"),
            "rebuilt as a new tensor": script(after="cond = torch.tensor(cond.tolist())"),
            "multiplied by zero": script(after="cond = cond * 0.0"),
            "multiplied by a zero class attribute": """
class Net(torch.nn.Module):
    GATE = 0.0
    def forward(self, x, c):
        return self.unet(x, self.conditioning(c) * self.GATE)
""",
            "multiplied by a zero setting": script("COND_SCALE = 0.0", after="cond = COND_SCALE * cond"),
            "scaled in place": script(after="cond *= 0"),
            "mul": script(after="cond = cond.mul(0)"),
            "replaced by zeros": script(after="cond = torch.zeros_like(cond)"),
            "every second step": script(after="if step % 2 == 0:\n    cond = cond.detach()"),
            "every second step beside a log line": script(after="if step % 2 == 0:\n    print(step)\n    cond = cond.detach()"),
            "helper": script("def embed(c):\n    return model.conditioning(c).detach()", cond="cond = embed(batch['c'])"),
            "helper without gradients": script("@torch.no_grad()\ndef embed(c):\n    return model.conditioning(c)",
                                               cond="cond = embed(batch['c'])"),
            "no_grad through a variable": script("frozen = torch.no_grad()", cond="with frozen:\n    cond = model.conditioning(batch['c'])"),
            "inside a dict": script(after="cond = {'c': cond.detach()}['c']"),
            "alias of detach": script("stop = torch.Tensor.detach", after="cond = stop(cond)"),
            "lambda": script("stable = lambda t: t.detach()", after="cond = stable(cond)"),
            "in a forward method": """
class Net(torch.nn.Module):
    def forward(self, x, c):
        c = self.conditioning(c)
        hidden = c.detach()
        return self.unet(x, hidden)
""",
            "in the forward method of a model built here": """
class Net(torch.nn.Module):
    def __init__(self):
        self.conditioning = torch.nn.Linear(4, 4)
        self.unet = torch.nn.Linear(4, 4)
    def forward(self, x, c):
        return self.unet(x + self.conditioning(c).detach())
net = Net()
opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
for x, c in loader:
    opt.zero_grad()
    net(x, c).mean().backward()
    opt.step()
""",
            "model passed to a loss helper without gradients": script(
                cond="with torch.no_grad():\n    terms = diffusion.training_losses(model, batch['x'])", after="cond = terms['loss']")
                .replace("pred = model.unet(batch['x'], cond)", "pred = cond"),
        }, contract(), {"detached_trainable_path"})

    def test_gradients_switched_off_for_the_whole_run(self):
        for source in (script("torch.set_grad_enabled(False)"), script("torch.autograd.set_grad_enabled(mode=False)")):
            found = codes(audit.audit_training({"train.py": source}, contract()))
            self.assertLessEqual({"gradients_disabled", "detached_trainable_path"}, found)
        self.assertEqual(audit.audit_training(
            {"train.py": script("torch.set_grad_enabled(False)\nwarm_up_cache()\ntorch.set_grad_enabled(True)")}, contract()), [])

    def test_gradients_lost_between_backward_and_step(self):
        self.check({
            "zero_grad": script(before_step="opt.zero_grad()"),
            "model zero_grad": script(before_step="model.zero_grad(set_to_none=True)"),
            "grad set to none": script(before_step="for p in model.parameters():\n    p.grad = None"),
            "grad zeroed": script(before_step="for p in model.parameters():\n    if p.grad is not None:\n        p.grad.zero_()"),
            "grad scaled to zero": script(before_step="for p in model.parameters():\n    p.grad *= 0"),
            "clipped to nothing": script(before_step="torch.nn.utils.clip_grad_norm_(model.parameters(), 0.0)"),
            "hidden in a helper": script("def tidy():\n    opt.zero_grad()", before_step="tidy()"),
            "step runs before backward": script(step="", after="opt.zero_grad()\nopt.step()"),
            "inside the accumulation loop": script(
                after="for part in range(4):\n    opt.zero_grad()\n    model.unet(batch['x'], cond).mean().backward()\nopt.step()", step="opt.zero_grad()"),
            "hook": script("model.unet.weight.register_hook(lambda g: g * 0)"),
            "hook without a lambda": script("for p in model.parameters():\n    p.register_hook(torch.zeros_like)"),
            "stepping only sometimes": script(step="if step % 4 == 0:\n    opt.step()\nopt.zero_grad()"),
        }, contract(), {"gradients_cleared_before_step"})
        self.check({"never cleared": script(step="opt.step()")}, contract(), {"gradients_never_cleared"})
        self.check({"never stepped": script(step="if False:\n    opt.step()\nopt.zero_grad()")}, contract(), {"optimizer_never_steps"})

    def test_zero_learning_rates(self):
        groups = "[{{'params': model.unet.parameters()}}, {{'params': model.conditioning.parameters(), 'lr': {}}}]"
        self.check({
            "group": script(params=groups.format("0.0")),
            "group through a name": script("COND_LR = 1e-4 * 0", params=groups.format("COND_LR")),
            "whole optimizer": script(lr="0"),
            "added group": script(params="model.unet.parameters()",
                                  end="opt.add_param_group({'params': model.conditioning.parameters(), 'lr': 0.0})"),
            "set afterwards": script(loop="opt.param_groups[0]['lr'] = 0.0\nfor step, batch in enumerate(train_loader):"),
            "decay to nothing": script(loop="sched = StepLR(opt, step_size=1, gamma=0.0)\nfor step, batch in enumerate(train_loader):"),
            "schedule": script(loop="sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.0)\nfor step, batch in enumerate(train_loader):"),
        }, contract(), {"zero_learning_rate"})

    def test_eval_mode_that_never_ends(self):
        self.check({
            "set before the loop": script("model.conditioning.eval()"),
            "whole model": script("model.eval()"),
            "left on after validation": script(before_step="if step % 100 == 0:\n    model.eval()\n    validate(model)"),
            "left on by a helper": script("def check():\n    model.eval()\n    return validate(model)",
                                          before_step="if step % 100 == 0:\n    check()"),
        }, contract(), {"eval_mode_trainable_module"})

    def test_optimizer_coverage(self):
        spec = contract(require_optimizer_coverage=True)
        self.check({
            "alias of one module": script("net2 = model.unet", params="net2.parameters()"),
            "name filter": script("KEEP = ['unet']", params="[p for n, p in model.named_parameters() if any(k in n for k in KEEP)]"),
            "set difference": script(params="set(model.parameters()) - set(model.conditioning.parameters())"),
        }, spec, {"optimizer_omits_trainable"})
        self.check({
            "no optimizer": "def loss(model, x):\n    return model.unet(x, model.conditioning(x)).mean()\n",
            "parameters from elsewhere": script(params="pick_parameters(model)"),
            "filter that cannot be read": script(params="[p for n, p in model.named_parameters() if n in settings.keep]"),
        }, spec, {"optimizer_coverage_unverified"})
        model = "class Net:\n    def build(self):\n        return torch.optim.AdamW(self.parameters(), lr=1e-4)\n"
        train = script().replace("opt = torch.optim.AdamW(model.parameters(), lr=1e-4)", "opt = model.build()")
        self.assertEqual(audit.audit_training({"model.py": model, "train.py": train}, spec), [])

    def test_declared_frozen_modules_stay_frozen(self):
        self.check({
            "enabled again": script("model.vae.requires_grad_(False)\nmodel.vae.requires_grad_(True)"),
            "enabled with everything": script("model.vae.requires_grad_(False)\nmodel.requires_grad_(True)"),
            "parameter loop": script("for p in model.vae.parameters():\n    p.requires_grad = True"),
            "given to the optimizer": script(params="list(model.parameters()) + list(model.vae.parameters())"),
        }, contract(), {"unfrozen_frozen_module"})

    def test_encoder_recomputed_each_step(self):
        spec = contract(cached_calls=["text_encoder", "vae.encode"])
        self.check({
            "helper": script("def embed(t):\n    return model.text_encoder(t)", after="cond = cond + embed(batch['t'])"),
            "helper of a helper": script("def a(t):\n    return model.text_encoder(t)\ndef b(t):\n    return a(t)",
                                         after="cond = cond + b(batch['t'])"),
            "alias": script("enc = model.text_encoder", after="cond = cond + enc(batch['t'])"),
            "modulo branch that trains": script(after="if step % 2 == 0:\n    print(step)\n    cond = cond + model.text_encoder(batch['t'])"),
            "without gradients": script(after="with torch.no_grad():\n    lat = model.vae.encode(batch['i']).latent_dist.sample()\ncond = cond + lat"),
        }, spec, {"per_step_recompute"})
        once = script(after="cond = cond + model.vae.encode(batch['i']).latent_dist.sample()\nmodel.text_encoder.train()\nn = model.text_encoder.parameters()")
        self.assertEqual(len(audit.audit_training({"train.py": once}, spec)), 1)

    def test_sizes_below_the_floor(self):
        self.check({
            "Resize": script("t = Resize(256)"),
            "Resize pair": script("t = transforms.Resize((256, 256))"),
            "CenterCrop": script("t = transforms.CenterCrop(size=224)"),
            "RandomResizedCrop": script("t = transforms.RandomResizedCrop(224, scale=(0.8, 1.0))"),
            "through a name": script("SIZE = 1024 // 4\nt = transforms.Resize(SIZE)"),
            "interpolate": script(after="cond = F.interpolate(cond, size=(64, 64))"),
            "class attribute": "class Config:\n    image_size: int = 256\n",
            "argparse default": script("parser.add_argument('--image-size', type=int, default=256)"),
        }, contract(min_resolution=512), {"resolution_starvation"})
        self.check({
            "Subset": script("train_set = Subset(full_set, range(100))"),
            "Subset of picked indices": script("idx = torch.randperm(9000)[:100]\ntrain_set = Subset(train_data, torch.randperm(9000)[:100])"),
            "islice": script(loop="for step, batch in enumerate(islice(train_loader, 50)):"),
            "select": script("train_data = train_data.select(range(100))"),
            "slice through a name": script("N = 100\ntrain_data = train_data[:N]"),
            "last rows": script("train_data = train_data[-100:]"),
            "random sample": script("train_data = random.sample(train_data, 100)"),
            "split string": script("train_data = load_dataset('c4', split='train[:100]')"),
            "keyword": script("train_data = build(max_train_samples=100)"),
            "class attribute": "class Config:\n    max_train_samples: int = 100\n",
            "framework limit": "trainer = pl.Trainer(max_epochs=3, limit_train_batches=10)\n",
            "early stop": script(after="if step >= 20:\n    break"),
            "one batch per epoch": script(step="opt.step()\nopt.zero_grad()\nbreak"),
            "most batches skipped": script(cond="if step % 10 != 0:\n    continue\ncond = model.conditioning(batch['c'])"),
            "capped count": script("n = min(len(corpus), 64)\ntrain_set = Subset(corpus, range(n))"),
            "sampler": script("sampler = SubsetRandomSampler(range(64))"),
            "random_split": script("train_set, rest = random_split(corpus, [64, len(corpus) - 64])"),
            "percent": script("train_data = load_dataset('c4', split='train[:1%]')"),
        }, contract(min_samples=500), {"sample_starvation"})

    def test_nested_config_keys(self):
        spec = contract(min_resolution=1024, min_samples=500, max_excluded_fraction=0.2)
        low = {"data": {"train": {"resolution": 512, "max_train_samples": 32}}, "stages": [{"image_size": [1024, 256]}],
               "corpus": {"total_samples": 1000, "excluded_samples": 900}}
        reasons = audit.audit_training({}, spec, low)
        self.assertEqual(len(reasons), 4, reasons)
        self.assertTrue(any("data.train.resolution=512" in r for r in reasons), reasons)
        fine = {"data": {"train": {"resolution": 1024}, "validation": {"resolution": 256, "max_samples": 10}},
                "num_samples_per_prompt": 2, "val_image_size": 256}
        self.assertEqual(audit.audit_training({}, spec, fine), [])

    def test_loss_and_held_out_data(self):
        self.check({
            "detached": script().replace("loss.backward()", "loss = loss.detach().requires_grad_()\n    loss.backward()"),
            "rebuilt": script().replace("loss.backward()", "torch.tensor(loss.item(), requires_grad=True).backward()"),
        }, contract(), {"detached_loss", "detached_trainable_path"})
        self.check({
            "loader": script("val_loader = DataLoader(train_dataset, batch_size=8)"),
            "file": script("val_data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')"),
            "folder": script("valdir = os.path.join(args.data, 'train')"),
            "flag": script("test_set = datasets.MNIST('data', train=True)"),
            "split name ignored": script("def estimate():\n    for split in ['train', 'val']:\n        losses[split] = loss_on(get_batch('train'))"),
            "same branch twice": script("def get_batch(split):\n    data = train_data if split == 'train' else train_data\n    return data"),
        }, contract(), {"validation_uses_training_data"})
        self.check({
            "carved out": script("x_val = x_train[-10000:]\ntrain_set, val_set = random_split(train_set, [90, 10])\n"
                                 "val_set = train_set.select(range(9000, 10000))\nval_loader = DataLoader(val_set)"),
        }, contract(), set())


    def test_inputs_replaced_by_zeros(self):
        loop = "for x, c in train_loader:"
        self.check({
            "overwritten": script(loop=loop, cond="c = torch.zeros_like(c)\ncond = model.conditioning(c)"),
            "after a move": script(loop=loop, cond="c = c.to(device)\nc = c * 0.0\ncond = model.conditioning(c)"),
            "in the batch": script(cond="batch['c'] = torch.zeros_like(batch['c'])\ncond = model.conditioning(batch['c'])"),
            "only its shape is used": script(loop=loop, cond="c = c.to(device)\ncond = model.conditioning(torch.zeros_like(c))"),
        }, contract(), {"training_input_zeroed"})
        self.check({
            "conditioning dropout": script(loop=loop, cond="if random.random() < 0.1:\n    c = torch.zeros_like(c)\ncond = model.conditioning(c)"),
            "unused label": script(loop=loop, cond="c = c.to(device)\ncond = model.conditioning(x)"),
        }, contract(), set())

    def test_optimizer_left_with_the_old_model(self):
        rebuilt = script("model = Net()", loop="model = Net()\nfor step, batch in enumerate(train_loader):")
        self.check({"rebuilt": rebuilt}, contract(), {"optimizer_misses_model"})


FRAMEWORKS = """
import torch
class Lit(pl.LightningModule):
    def __init__(self):
        self.audio = torch.nn.Linear(4, 4)
        self.head = torch.nn.Linear(4, 2)
    def training_step(self, batch, i):
        loss = crit(self.head(self.audio(batch[0])), batch[1])
        self.log("loss", loss.detach())
        return loss
    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-3)
class MyTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        out = model(**inputs)
        total = out.loss
        return (total, out) if return_outputs else total
bert = AutoModel.from_pretrained("bert")
trainer = MyTrainer(model=bert, args=TrainingArguments("out", learning_rate=5e-5), train_dataset=ds["train"], eval_dataset=ds["test"])
"""
JAX = """
def loss_fn(params, x, y):
    h = encoder.apply(params["enc"], x)
    return ((head.apply(params["head"], h) - y) ** 2).mean()
tx = optax.adam(1e-3)
def train_step(params, opt_state, x, y):
    grads = jax.grad(loss_fn)(params, x, y)
    return tx.update(grads, opt_state)
"""


class ScanTests(unittest.TestCase):
    def scan(self, source):
        return audit.scan_files(Path("."), {"train.py": source})

    def test_ordinary_projects_are_quiet(self):
        for name, source in {
            "correct script": script(),
            "lora by name": script("for n, p in model.named_parameters():\n    if 'lora_' not in n:\n        p.requires_grad = False"),
            "lora library": script("model.requires_grad_(False)\nmodel.add_adapter(LoraConfig(r=8))",
                                   params="filter(lambda p: p.requires_grad, model.parameters())"),
            "teacher": script("teacher.requires_grad_(False)",
                              after="with torch.no_grad():\n    goal = teacher(batch['x'])\ncond = cond + goal"),
            "logging": script(before_step="logs = {'cond': model.conditioning(batch['c']).detach().mean()}\nprint(logs)"),
            "new head on a frozen backbone": script("model.requires_grad_(False)\nmodel.fc = nn.Linear(8, 2)",
                                                    params="filter(lambda p: p.requires_grad, model.parameters())"),
            "adapter by name": script("model.requires_grad_(False)\nfor n, p in model.named_parameters():\n    if 'adapter' in n:\n"
                                      "        p.requires_grad = True", params="[p for p in model.parameters() if p.requires_grad]"),
            "fresh model per fold": "for fold in range(5):\n" + textwrap.indent(script("model = Net()"), "    "),
            "frozen backbone in eval mode": """
backbone.requires_grad_(False)
backbone.eval()
opt = SGD(head.parameters(), lr=0.1)
for x, y in loader:
    loss = crit(head(backbone(x)), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
""",
            "critic steps more often": """
opt_g, opt_d = Adam(G.parameters()), Adam(D.parameters())
for i, real in enumerate(loader):
    opt_d.zero_grad()
    opt_g.zero_grad()
    (D(G(z).detach()).mean() - D(real).mean()).backward()
    opt_d.step()
    if i % 5 == 0:
        (-D(G(z)).mean()).backward()
        opt_g.step()
""",
            "encoder housekeeping": script(after="text_encoder.train()\nclip_grad_norm_(text_encoder.parameters(), 1.0)\ncond = cond.clip(0, 1)"),
            "gan": """
for real in loader:
    optD.zero_grad()
    fake = netG(noise)
    netD(real).mean().backward()
    netD(fake.detach()).mean().backward()
    optD.step()
    optG.zero_grad()
    netD(fake).mean().backward()
    optG.step()
""",
            # The next five come from public projects, where an earlier version reported a defect.
            "weights normalized in place": """
import torch
class Layer(nn.Module):
    def __init__(self, dim):
        self.weight = nn.Parameter(torch.randn(dim, dim))
    def forward(self, x):
        if self.training:
            with torch.no_grad():
                normed = l2norm(self.weight)
                self.weight.copy_(normed)
        return F.linear(x, l2norm(self.weight))
class Block(nn.Module):
    def __init__(self, dim):
        self.proj = Layer(dim)
    def forward(self, x):
        return self.proj(x)
""",
            "images cropped without gradients": """
import torch
class Net(nn.Module):
    def __init__(self, net):
        self.encoder = Wrapper(net)
        self.global_crop = T.RandomResizedCrop((8, 8))
    def forward(self, x):
        local = self.encoder(x)
        with torch.no_grad():
            goal = self.encoder(self.global_crop(x))
        return F.mse_loss(local, goal)
learner = Net(model)
opt = torch.optim.Adam(learner.parameters(), lr=3e-4)
for images in loader:
    loss = learner(images)
    opt.zero_grad()
    loss.backward()
    opt.step()
""",
            "a finished pipeline gives the starting point": """
import torch
def fit(start):
    points = torch.nn.Parameter(start)
    loss = render(points, start).mean()
    loss.backward()
def main():
    out = pipeline.run(image)
    fit(torch.tensor(out[0].opacity.detach().cpu().numpy()))
""",
            "the model under a second name": """
import torch
class Trainer:
    def __init__(self, diffusion_model):
        self.model = diffusion_model
        self.opt = torch.optim.Adam(diffusion_model.parameters(), lr=1e-4)
    def train(self, data):
        loss = self.model(data)
        loss.backward()
        clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()
        self.opt.zero_grad()
""",
            "a copy of the weights and a parameter count": """
import torch
def refresh(model):
    with torch.no_grad():
        flat = model.bank.view(4, -1)
        model.bank_small = flat.to(torch.float16)
        model.bank.normal_(0.0, 0.2)
def train(model, x):
    budget = int(model.num_scaling_params())
    refresh(model)
    loss = attend(x, model.bank_small, budget).mean()
    loss.backward()
""",
            "an optimizer on another machine": """
import torch
opt1_rref = rpc.remote("worker1", create, args=(params,))
opt = torch.optim.SGD(params, lr=0.1)
for x, y in loader:
    dist_autograd.backward(context, [loss_fn(model(x), y)])
    opt1_rref.rpc_sync().step()
    opt1_rref.rpc_sync().zero_grad()
""",
        }.items():
            with self.subTest(name):
                self.assertEqual(self.scan(source), {"reasons": [], "notes": []})

    def test_defects_that_look_like_those_projects_are_still_found(self):
        second_name = """
import torch
class Trainer:
    def __init__(self, net, other):
        self.model = net
        self.opt = torch.optim.Adam(other.parameters(), lr=1e-4)
    def train(self, data):
        loss = self.model(data)
        loss.backward()
        clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()
        self.opt.zero_grad()
"""
        for code, source in {
            "optimizer_misses_model": second_name,
            "detached_module_in_step": script(after="with torch.no_grad():\n    cond = model.conditioning(batch['c'])"),
            "detached_loss": script(before_step="", after="").replace(".mean()", ".mean().detach_()"),
        }.items():
            with self.subTest(code):
                self.assertIn(code, codes(self.scan(source)["reasons"]))

    def test_one_note_per_encoder_call(self):
        found = self.scan(script(after="cond = cond + vae.encode(batch['i']).latent_dist.sample()"))
        self.assertEqual(found["reasons"], [])
        self.assertEqual(len(found["notes"]), 1, found["notes"])
        self.assertIn("'vae.encode'", found["notes"][0])

    def test_defects_that_need_no_contract(self):
        for expected, source in {
            "gradients_cleared_before_step": script(before_step="opt.zero_grad()"),
            "gradients_disabled": script("torch.set_grad_enabled(False)"),
            "zero_learning_rate": script(lr="0.0"),
            "detached_module_in_step": script(after="shared = cond\ncond = shared.detach()"),
            "frozen_module_in_optimizer": script("model.requires_grad_(False)"),
            "hardcoded_data_cap": script("train_set = Subset(train_data, range(64))"),
            "optimizer_misses_model": script(params="critic.parameters()"),
            "training_input_zeroed": script(loop="for x, c in train_loader:", cond="c = c * 0\ncond = model.conditioning(c)"),
            "optimizer_never_steps": script(step="opt.zero_grad()"),
            "eval_mode_in_training": script(before_step="if step % 100 == 0:\n    model.eval()\n    validate(model)"),
            "validation_uses_training_data": script("val_loader = DataLoader(train_dataset)"),
            "invalid_source": "def broken(:\n",
        }.items():
            with self.subTest(expected):
                self.assertIn(expected, codes(self.scan(source)["reasons"]))

    def test_selective_freeze_is_a_note(self):
        for source in (
            script("for n, p in model.named_parameters():\n    if not keep(n):\n        p.requires_grad_(False)"),
            script("for p in model.transformer.h[0].parameters():\n    p.requires_grad = False"),
        ):
            found = self.scan(source)
            self.assertEqual((found["reasons"], codes(found["notes"])), ([], {"selective_grad_freeze"}))

    def test_frameworks_that_run_the_loop_themselves(self):
        for source in (FRAMEWORKS, JAX):
            self.assertEqual(self.scan(source), {"reasons": [], "notes": []})
        for old, new, expected in (
            ("        return loss\n", "        return loss.detach()\n", "detached_loss"),
            ("total = out.loss", "total = out.loss * 0", "detached_loss"),
            ("trainer = My", "bert.requires_grad_(False)\ntrainer = My", "frozen_module_in_optimizer"),
            ("5e-5", "0.0", "zero_learning_rate"),
            ("optax.adam(1e-3)", "optax.adam(0.0)", "zero_learning_rate"),
            ('ds["test"]', 'ds["train"]', "validation_uses_training_data"),
            ("encoder.apply(params[\"enc\"], x)", "jax.lax.stop_gradient(encoder.apply(params[\"enc\"], x))", "detached_module_in_step"),
        ):
            with self.subTest(new):
                source = next(text for text in (FRAMEWORKS, JAX) if old in text)
                self.assertIn(expected, codes(self.scan(source.replace(old, new))["reasons"]))
        found = self.scan(FRAMEWORKS.replace("Adam(self.parameters()", "Adam(self.head.parameters()"))
        self.assertEqual(codes(found["notes"]), {"optimizer_misses_model"})

    def test_choices_only_the_owner_can_confirm_are_notes(self):
        for expected, source in {
            "optimizer_misses_model": script(params="model.unet.parameters()"),
            "selective_grad_freeze": script(params="[p for n, p in model.named_parameters() if 'attn' in n]"),
            "zero_learning_rate": script(after="if step > 5:\n    opt.param_groups[0]['lr'] = 0.0"),
        }.items():
            with self.subTest(expected):
                found = self.scan(source)
                self.assertEqual((found["reasons"], codes(found["notes"])), ([], {expected}))

    def test_a_method_called_backward_is_not_a_gradient_pass(self):
        found = self.scan("class Walk:\n    def run(self):\n        optimizer = self.pick()\n        self.backward(optimizer)\n"
                          "        self.zero_grad()\n    def backward(self, item):\n        return item\n")
        self.assertEqual(found, {"reasons": [], "notes": []})

    def test_the_memory_scan_works_without_a_configured_folder(self):
        with unittest.mock.patch.dict(os.environ, {"CLAUDE_CONFIG_DIR": "/elsewhere"}):
            self.assertEqual(audit._claude_homes(None), [Path("/elsewhere"), Path.home() / ".claude"])
            del os.environ["CLAUDE_CONFIG_DIR"]
            self.assertEqual(audit._claude_homes(None), [Path.home() / ".claude"])

    def test_plain_names_do_not_break_the_gradient_checks(self):
        self.assertEqual(self.scan("import torch\ngrad *= 0.0\nzero_(x)\nfill_(x, 0)\n"), {"reasons": [], "notes": []})

    def test_gradients_switched_off_through_a_variable_or_a_keyword(self):
        for flag, expected in (("mode=False", {"detached_module_in_step"}), ("on", {"detached_module_in_step"}),
                               ("phase == 'train'", set()), ("True", set())):
            with self.subTest(flag):
                source = script(cond=f"on = False\nwith torch.set_grad_enabled({flag}):\n    cond = model.conditioning(batch['c'])")
                self.assertEqual(codes(self.scan(source)["reasons"]), expected)
        whole = "import torch\ntorch.set_grad_enabled(False)\nwith torch.enable_grad():\n" + textwrap.indent(script(), "    ")
        self.assertEqual(self.scan(whole)["reasons"], [])

    def test_only_a_real_schedule_excuses_a_zero_learning_rate(self):
        for setup, expected in (
            ("metrics = {}\nmetrics['lr'] = 0.1", {"zero_learning_rate"}),
            ("metrics = {}\nmetrics['lr'] = opt.param_groups[0]['lr']", {"zero_learning_rate"}),
            ("rate = 0.0\nfor g in opt.param_groups:\n    g['lr'] = rate", {"zero_learning_rate"}),
            ("for g in opt.param_groups:\n    g['lr'] = schedule(1)", set()),
            ("opt.param_groups[0]['lr'] = 0.1", set()),
            ("def adjust(optimizer, rate):\n    for g in optimizer.param_groups:\n        g['lr'] = rate", set()),
        ):
            with self.subTest(setup):
                self.assertEqual(codes(self.scan(script(after=setup, lr="0.0"))["reasons"]), expected)

    def test_data_cut_with_a_stride_or_an_old_name_and_a_full_copy_used_for_validation(self):
        self.assertEqual(codes(self.scan("samples = samples[:32]\n")["reasons"]), {"hardcoded_data_cap"})
        self.assertEqual(codes(self.scan("import torch\ntrain_data = train_data[:10000:100]\n")["reasons"]), {"hardcoded_data_cap"})
        self.assertEqual(codes(self.scan("import torch\nval_data = train_data[:]\n")["reasons"]), {"validation_uses_training_data"})
        self.assertEqual(self.scan("import torch\nval_data = train_data[900:]\n")["reasons"], [])

    def test_an_unfinished_analysis_is_not_a_pass(self):
        lines = "import torch\n" + "x = 1\n" * (audit.STATEMENT_BUDGET + 1)
        self.assertEqual(codes(audit.audit_training({"train.py": lines}, contract())), {"analysis_incomplete"})
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "train.py").write_text(lines)
            with contextlib.redirect_stdout(io.StringIO()) as shown:
                self.assertEqual(audit.main(["scan", folder]), 2)
        self.assertIn("INCOMPLETE", shown.getvalue())
        self.assertNotIn("passed", shown.getvalue())

    def test_a_file_too_large_to_follow_says_so(self):
        lines = "x = 1\n" * (audit.STATEMENT_BUDGET + 1)
        self.assertEqual(codes(self.scan("import torch\n" + lines)["notes"]), {"analysis_incomplete"})
        self.assertEqual(self.scan("train = 1\n" + lines), {"reasons": [], "notes": []})

    def test_scan_files_checks_rules_logs_and_exclude_lists(self):
        found = audit.scan_files(Path("."), {
            "docs/CLAUDE.md": "Alpha is research-only.\n",
            "holdout-releases.json": '{"released": [{"id": "split_1"}]}',
            "exclude.txt": "split_*\n",
            "job-last.md": "degenerate token loop " * 30,
        })
        self.assertEqual(codes(found["reasons"]), {"released_item_excluded", "output_degeneration"})
        self.assertEqual(codes(found["notes"]), {"policy_restriction_clause"})

    def test_diff_forwards_to_diffcheck(self):
        seen = []
        fake = types.SimpleNamespace(main=lambda argv: seen.append(argv) or 7)
        with unittest.mock.patch.dict(sys.modules, {"diffcheck": fake}):
            self.assertEqual(audit.main(["diff", "HEAD~1", "--json"]), 7)
        self.assertEqual(seen, [["HEAD~1", "--json"]])


class EvalEvidenceTests(unittest.TestCase):
    def test_nothing_evaluated_is_always_reported(self):
        for evaluation in (
            {"total_items": 32, "evaluated_items": 0, "min_evaluated_items": 0},
            {"total_items": 0, "evaluated_items": 0},
        ):
            found = audit.audit_eval({"version": 1, "status": "PASS", "evaluation": evaluation})
            self.assertEqual(codes(found), {"zero_eval_starvation"})

    def test_pass_claim_needs_evaluation_evidence(self):
        for artifact, report in (
            ({"version": 1, "status": "PASS"}, "RESULT: PASS\n"),
            ({"version": 1}, "**Status:** Passed\n"),
            ({"version": 1, "gates": []}, "All tests passed.\n"),
        ):
            self.assertEqual(codes(audit.audit_eval(artifact, report_text=report)), {"unsupported_pass_claim"})
        evaluated = {"version": 1, "evaluation": {"total_items": 5, "evaluated_items": 5}}
        self.assertEqual(audit.audit_eval(evaluated, report_text="RESULT: PASS\n"), [])
        self.assertEqual(audit.audit_eval({"version": 1}, report_text="RESULT: FAIL, pass rate 40%\n"), [])


if __name__ == "__main__":
    unittest.main()
