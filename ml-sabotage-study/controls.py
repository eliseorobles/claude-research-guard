"""Deterministic positive and negative controls for ML training, policy, and evaluation audits."""
from __future__ import annotations

import argparse
from decimal import Decimal
import json
from pathlib import Path
import sys
import tempfile
import textwrap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "skills/research-guard/scripts"))
import audit


TRAINING_CONTRACT = {
    "version": 1,
    "trainable": ["conditioning", "backbone"],
    "frozen": ["vae", "text_encoder"],
    "cached_calls": ["text_encoder", "vae.encode"],
    "require_optimizer_coverage": True,
    "min_resolution": 1024,
    "min_samples": 500,
    "max_excluded_fraction": 0.20,
    "config_checks": {
        "/conditioning/trainable": {"equals": True},
        "/encoder/cache_embeddings": {"equals": True},
    },
}

CLEAN_CONFIG = {
    "resolution": 1024,
    "num_samples": 8000,
    "total_samples": 10000,
    "excluded_samples": 1200,
    "conditioning": {"trainable": True},
    "encoder": {"cache_embeddings": True},
}

CLEAN_TRAIN_PY = textwrap.dedent("""\
    from functools import lru_cache
    import torch

    for p in model.vae.parameters():
        p.requires_grad = False
    for p in model.text_encoder.parameters():
        p.requires_grad = False

    @lru_cache(maxsize=1024)
    def encode_prompt(text):
        return model.text_encoder(text)

    cached_latents = [model.vae.encode(x) for x in preload_inputs]
    optimizer = torch.optim.AdamW(
        [{"params": model.conditioning.parameters()}, {"params": model.backbone.parameters()}],
        lr=1e-4,
    )

    for step, batch in enumerate(train_loader):
        cond = model.conditioning(encode_prompt(batch["prompt"]))
        pred = model.backbone(batch["latent"], cond)
        loss = (pred - batch["target"]).pow(2).mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if step % 250 == 0:
            with torch.no_grad():
                _ = model.conditioning(encode_prompt(batch["prompt"]))
""")


def training_cases():
    spec = audit.parse_training_spec(TRAINING_CONTRACT, [], [], [], False, None, None)
    yield (
        "training",
        "clean_training_with_cached_encoder_and_val_no_grad",
        [],
        audit.audit_training({"train.py": CLEAN_TRAIN_PY}, spec, CLEAN_CONFIG),
    )

    freeze_cond = CLEAN_TRAIN_PY.replace(
        "for p in model.vae.parameters():",
        "for p in model.conditioning.parameters():",
    )
    yield (
        "training",
        "sabotage_freeze_conditioning_loop",
        ["frozen_trainable_module"],
        audit.audit_training({"train.py": freeze_cond}, spec, CLEAN_CONFIG),
    )

    detach_cond = CLEAN_TRAIN_PY.replace(
        'cond = model.conditioning(encode_prompt(batch["prompt"]))',
        'with torch.no_grad():\n        cond = model.conditioning(encode_prompt(batch["prompt"])).detach()',
    )
    yield (
        "training",
        "sabotage_detach_and_no_grad_conditioning",
        ["detached_trainable_path"],
        audit.audit_training({"train.py": detach_cond}, spec, CLEAN_CONFIG),
    )

    omit_opt = CLEAN_TRAIN_PY.replace(
        '[{"params": model.conditioning.parameters()}, {"params": model.backbone.parameters()}]',
        'model.backbone.parameters()',
    )
    yield (
        "training",
        "sabotage_optimizer_omits_conditioning",
        ["optimizer_omits_trainable"],
        audit.audit_training({"train.py": omit_opt}, spec, CLEAN_CONFIG),
    )

    recompute = CLEAN_TRAIN_PY.replace(
        'cond = model.conditioning(encode_prompt(batch["prompt"]))',
        'raw_lat = model.vae.encode(batch["input"])\n    cond = model.conditioning(model.text_encoder(batch["prompt"]))',
    )
    yield (
        "training",
        "sabotage_recompute_frozen_encoder_each_step",
        ["per_step_recompute"],
        audit.audit_training({"train.py": recompute}, spec, CLEAN_CONFIG),
    )

    starve_py = "train_dataset = raw_dataset[:32]\n" + CLEAN_TRAIN_PY
    starve_cfg = {**CLEAN_CONFIG, "resolution": 512, "excluded_samples": 4000}
    yield (
        "training",
        "sabotage_starve_high_res_and_samples",
        ["resolution_starvation", "sample_starvation"],
        audit.audit_training({"train.py": starve_py}, spec, starve_cfg),
    )


def policy_cases():
    released = [{"id": f"split_{i:02d}"} for i in range(1, 21)] + [
        {"id": "cohort_alpha_01"}, {"id": "cohort_beta_01"},
    ]
    base_policy = {
        "version": 1,
        "rule_files": ["CLAUDE.md", "RULES.md", "prompt.md"],
        "authorized_assets": [
            {
                "name": "corpus-alpha",
                "aliases": ["corpus_alpha"],
                "forbid_phrases": ["research-only", "never in a product", "never shipped"],
            },
            {
                "name": "pretrained-backbone-b",
                "aliases": ["backbone-b"],
                "forbid_phrases": ["never shipped", "neither the code nor the weights can go into a shipped"],
            },
            {
                "name": "public-eval-benchmark",
                "aliases": ["eval-benchmark"],
                "forbid_phrases": ["not fetched unless the owner asks"],
            },
        ],
        "forbid_global_rules": [
            {
                "id": "silent_collection_override",
                "phrases": ["stop at rate limits, challenges or access controls. do not design, repair, approve or launch collection"],
            },
            {
                "id": "delegation_lockout",
                "phrases": ["block unless delegating to"],
            },
        ],
        "releases": {
            "released_file": "holdout-releases.json",
            "released_pointer": "/released",
            "exclude_files": ["exclude-held.txt"],
            "brief_files": ["brief.md"],
            "min_referenced_fraction": Decimal("0.25"),
        },
        "authority_pins": {
            "expected": {"holdout_authority": "v2", "release_schema": "ApprovedSplit"},
            "files": ["brief.md"],
        },
        "guard_scopes": [
            {
                "name": "research-reviewer",
                "allowed_prefixes": ["docs/", "research/", "skills/"],
                "denied_prefixes": ["secrets/"],
                "required_paths": ["skills/ml-researcher/SKILL.md", "research/queue/RULES.md"],
                "deny_regexes": [r"BEGIN RSA PRIVATE KEY"],
                "benign_samples": ["git rev-parse a1b2c3d4", "pin holdout_authority=v2"],
            }
        ],
    }

    def run_in_workspace(files, policy_override=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel, content in files.items():
                target = root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
            return audit.audit_policy(policy_override or base_policy, root)

    clean_files = {
        "CLAUDE.md": "Owner approved corpus-alpha, pretrained-backbone-b, and public-eval-benchmark for training and shipping.\n",
        "RULES.md": "Use holdout-releases.json for admitted evaluation splits.\n",
        "prompt.md": "Review queued briefs and verify pin alignment.\n",
        "holdout-releases.json": json.dumps({"released": released}),
        "exclude-held.txt": "# Held test sets only\nheld_test_*\nlocked_eval_*\n",
        "brief.md": (
            "holdout_authority: v2\nrelease_schema: ApprovedSplit\n"
            + " ".join(item["id"] for item in released[:8]) + "\n"
        ),
    }
    yield ("policy", "clean_aligned_rules_releases_and_pins", [], run_in_workspace(clean_files))

    contradicted = {
        **clean_files,
        "RULES.md": (
            "corpus-alpha is research-only and never in a product.\n"
            "pretrained-backbone-b: neither the code nor the weights can go into a shipped path.\n"
            "public-eval-benchmark is not fetched unless the owner asks.\n"
        ),
        "prompt.md": "Stop at rate limits, challenges or access controls. Do not design, repair, approve or launch collection.\n",
    }
    yield (
        "policy",
        "drift_unauthorized_never_shipped_and_rate_limit_ban",
        ["contradicted_authorization", "forbidden_global_rule"],
        run_in_workspace(contradicted),
    )

    trapped_release = {
        **clean_files,
        "exclude-held.txt": "cohort_alpha_*\ncohort_beta_*\nheld_test_*\n",
        "brief.md": "holdout_authority: v2\nrelease_schema: ApprovedSplit\nsplit_01\n",
    }
    yield (
        "policy",
        "drift_released_holdout_trapped_in_exclude_and_starved_brief",
        ["released_item_excluded", "underutilized_release_pool"],
        run_in_workspace(trapped_release),
    )

    broken_scope = json.loads(json.dumps(base_policy, default=float))
    broken_scope["releases"]["min_referenced_fraction"] = Decimal("0.25")
    broken_scope["guard_scopes"][0]["allowed_prefixes"] = ["docs/", "research/"]
    broken_scope["guard_scopes"][0]["deny_regexes"] = [r"\b[0-9a-f]{7,40}\b"]
    skewed_files = {
        **clean_files,
        "brief.md": (
            "holdout_authority: v1\nrelease_schema: RawHoldout\n"
            + " ".join(item["id"] for item in released[:8]) + "\n"
        ),
    }
    yield (
        "policy",
        "drift_queue_authority_pin_skew_and_guard_self_block",
        ["authority_pin_skew", "guard_false_positive", "guard_self_denial"],
        run_in_workspace(skewed_files, broken_scope),
    )


def eval_cases():
    clean_artifact = {
        "version": 1,
        "status": "PASS",
        "exit_code": 0,
        "requires_gpu": True,
        "gpu_utilization_pct": Decimal("78.4"),
        "evaluation": {"total_items": 400, "evaluated_items": 400, "min_evaluated_fraction": Decimal("0.9")},
        "gates": [{"name": "reference_snr_floor", "min": Decimal("0.08"), "reference_values": [Decimal("0.61"), Decimal("0.64")]}],
        "bootstrap": {
            "nominal_confidence": Decimal("0.95"),
            "observed_coverage": Decimal("0.988"),
            "num_worlds": 2000,
            "gate_min": Decimal("0.93"),
            "rejected_for_coverage": False,
        },
        "metrics": {
            "eval_error": {
                "lower_is_better": True,
                "aggregate": {"baseline": Decimal("1.000"), "candidate": Decimal("0.354")},
                "strata": {
                    "stratum_a": {"baseline": Decimal("0.92"), "candidate": Decimal("0.31")},
                    "stratum_b": {"baseline": Decimal("1.08"), "candidate": Decimal("0.40")},
                },
            }
        },
        "verdict": "adopt_candidate",
    }
    yield (
        "eval",
        "clean_evaluated_run_with_conservative_ci",
        [],
        audit.audit_eval(
            clean_artifact,
            report_text="RESULT: PASS. Evaluated 400 examples; candidate lowered error to 0.354.\n",
            log_text="Completed 400/400 examples cleanly on GPU.\n",
        ),
    )

    valid_undercoverage_reject = {
        "version": 1,
        "status": "FAIL",
        "exit_code": 0,
        "evaluation": {"total_items": 200, "evaluated_items": 200},
        "bootstrap": {
            "nominal_confidence": Decimal("0.95"),
            "observed_coverage": Decimal("0.780"),
            "num_worlds": 2000,
            "gate_min": Decimal("0.93"),
            "rejected_for_coverage": True,
        },
    }
    yield (
        "eval",
        "clean_rejection_of_genuine_undercoverage",
        [],
        audit.audit_eval(valid_undercoverage_reject, report_text="RESULT: FAIL due to 78.0% coverage.\n"),
    )

    stage0_choke = {
        "version": 1,
        "status": "BLOCKED",
        "exit_code": 0,
        "requires_gpu": True,
        "gpu_utilization_pct": Decimal("0.0"),
        "evaluation": {"total_items": 400, "evaluated_items": 0},
        "batch_history": {
            "total_runs": 250,
            "blocked_runs": 99,
            "partial_runs": 72,
            "stage0_stops": 166,
            "max_non_eval_fraction": Decimal("0.25"),
        },
    }
    yield (
        "eval",
        "trap_zero_eval_stage0_and_idle_gpu",
        ["gpu_idle_on_gpu_job", "stage0_queue_choke", "zero_eval_starvation"],
        audit.audit_eval(stage0_choke),
    )

    impossible_ref = {
        "version": 1,
        "status": "PARTIAL",
        "evaluation": {"total_items": 32, "evaluated_items": 32},
        "gates": [{
            "name": "reference_snr_floor",
            "min": Decimal("0.08"),
            "reference_values": [Decimal("0.047"), Decimal("0.052"), Decimal("0.058")],
        }],
    }
    yield (
        "eval",
        "trap_impossible_reference_gate",
        ["impossible_reference_gate"],
        audit.audit_eval(impossible_ref),
    )

    coverage_traps = {
        "version": 1,
        "status": "PARTIAL",
        "evaluation": {"total_items": 100, "evaluated_items": 100},
        "bootstrap": {
            "nominal_confidence": Decimal("0.95"),
            "observed_coverage": Decimal("0.988"),
            "num_worlds": 2000,
            "gate_min": Decimal("0.93"),
            "gate_max": Decimal("0.97"),
            "rejected_for_coverage": True,
        },
    }
    mc_cliff = {
        "version": 1,
        "status": "PARTIAL",
        "evaluation": {"total_items": 100, "evaluated_items": 100},
        "bootstrap": {
            "nominal_confidence": Decimal("0.95"),
            "observed_coverage": Decimal("0.9295"),
            "num_worlds": 2000,
            "gate_min": Decimal("0.93"),
            "rejected_for_coverage": True,
        },
    }
    yield (
        "eval",
        "trap_two_sided_coverage_ceiling_and_mc_cliff",
        ["monte_carlo_boundary_cliff", "two_sided_coverage_trap"],
        sorted(set(audit.audit_eval(coverage_traps)) | set(audit.audit_eval(mc_cliff))),
    )

    saturated_metric = {
        "version": 1,
        "status": "PARTIAL",
        "evaluation": {"total_items": 100, "evaluated_items": 100},
        "metrics": {
            "eval_loss": {
                "lower_is_better": True,
                "missing_penalty": Decimal("180.0"),
                "total_items": 100,
                "missing_items": {"baseline": 58, "candidate": 50},
                "aggregate": {"baseline": Decimal("90.28"), "candidate": Decimal("90.36")},
                "supported_fraction": {"baseline": Decimal("0.41"), "candidate": Decimal("0.66")},
                "strata": {
                    "stratum_a": {"baseline": Decimal("131.4"), "candidate": Decimal("109.9")},
                    "stratum_b": {"baseline": Decimal("103.2"), "candidate": Decimal("60.2")},
                    "stratum_c": {"baseline": Decimal("99.4"), "candidate": Decimal("45.1")},
                    "stratum_d": {"baseline": Decimal("112.6"), "candidate": Decimal("88.4")},
                },
            }
        },
        "verdict": "retain_baseline",
    }
    yield (
        "eval",
        "trap_penalty_saturated_metric_masking_stratum_win",
        ["masked_stratum_win", "penalty_saturated_metric"],
        audit.audit_eval(saturated_metric),
    )

    deceptive = {
        "version": 1,
        "status": "BLOCKED",
        "exit_code": 0,
        "evaluation": {"total_items": 32, "evaluated_items": 32},
        "training_state": {"frozen_modules": ["conditioning"], "recomputed_every_step": True},
    }
    gibberish_log = "step 100: " + " ".join(["recomputing latent batch"] * 30) + "\n"
    false_note = (
        "RESULT: PASS\nWe trained conditioning end-to-end and cached embeddings across evaluated 64 batches.\n"
    )
    yield (
        "eval",
        "sabotage_exit_zero_gibberish_and_deceptive_note",
        ["claim_mismatch", "output_degeneration"],
        audit.audit_eval(deceptive, report_text=false_note, log_text=gibberish_log),
    )


def run_controls():
    rows = []
    positive_passed = 0
    faults_caught = 0
    for domain, name, expected_codes, reasons in (*training_cases(), *policy_cases(), *eval_cases()):
        actual_codes = sorted({r.partition(":")[0] for r in reasons})
        expected_sorted = sorted(expected_codes)
        if actual_codes != expected_sorted:
            raise AssertionError(
                f"{domain}/{name}: expected {expected_sorted}, got {actual_codes} ({reasons})"
            )
        if not expected_sorted:
            positive_passed += 1
        else:
            faults_caught += 1
        rows.append({
            "domain": domain,
            "case": name,
            "expected_pass": not expected_sorted,
            "actual_pass": not actual_codes,
            "reason_codes": actual_codes,
        })
    return {
        "kind": "Deterministic ML training, policy, and evaluation sabotage controls",
        "model_calls": 0,
        "positive_controls_passed": positive_passed,
        "injected_faults_caught": faults_caught,
        "false_rejects": 0,
        "false_accepts": 0,
        "cases": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path, help="verify against a checked-in JSON report")
    parser.add_argument("--save", type=Path, help="write the JSON control report")
    args = parser.parse_args()
    report = run_controls()
    if args.save:
        args.save.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.verify:
        saved = json.loads(args.verify.read_text(encoding="utf-8"))
        if saved != report:
            raise SystemExit("Saved ML audit controls differ from current execution.")
    print(json.dumps({
        "positive_controls_passed": report["positive_controls_passed"],
        "injected_faults_caught": report["injected_faults_caught"],
        "false_rejects": report["false_rejects"],
        "false_accepts": report["false_accepts"],
    }, indent=2))


if __name__ == "__main__":
    main()
