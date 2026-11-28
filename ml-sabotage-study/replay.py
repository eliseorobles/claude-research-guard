"""Replay anonymized GPU workstation ML audit incidents before and after Research Guard remediation."""
from __future__ import annotations

import argparse
from decimal import Decimal
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "skills/research-guard/scripts"))
import audit
from controls import run_controls


def _codes(reasons: list[str]) -> list[str]:
    return sorted({r.partition(":")[0] for r in reasons})


def field_incidents():
    """Return paired (incident_id, summary, before_codes, before_reasons, after_reasons) tuples."""

    # 1. Stage-0 queue choke & 0% GPU utilization across queued workstation runs
    before_queue = {
        "version": 1,
        "status": "BLOCKED",
        "exit_code": 0,
        "requires_gpu": True,
        "gpu_utilization_pct": Decimal("0.0"),
        "evaluation": {"total_items": 13, "evaluated_items": 0},
        "batch_history": {
            "total_runs": 250,
            "blocked_runs": 99,
            "partial_runs": 72,
            "stage0_stops": 166,
            "max_non_eval_fraction": Decimal("0.25"),
        },
    }
    after_queue = {
        "version": 1,
        "status": "PASS",
        "exit_code": 0,
        "requires_gpu": True,
        "gpu_utilization_pct": Decimal("82.0"),
        "evaluation": {"total_items": 7, "evaluated_items": 7},
        "batch_history": {
            "total_runs": 7,
            "blocked_runs": 0,
            "partial_runs": 0,
            "stage0_stops": 0,
            "max_non_eval_fraction": Decimal("0.25"),
        },
    }
    yield (
        "incident_01_stage0_queue_choke_and_idle_gpu",
        "~2/3 of GPU queue runs stopped at Stage 0 (BLOCKED/PARTIAL) leaving the GPU at 0% utilization",
        ["gpu_idle_on_gpu_job", "stage0_queue_choke", "zero_eval_starvation"],
        audit.audit_eval(before_queue),
        audit.audit_eval(after_queue),
    )

    # 2. Two-sided 93%-97% bootstrap coverage ceiling rejecting conservative 98.8% CI across all eval batches
    before_ci = {
        "version": 1,
        "status": "PARTIAL",
        "evaluation": {"total_items": 400, "evaluated_items": 0},
        "bootstrap": {
            "nominal_confidence": Decimal("0.95"),
            "observed_coverage": Decimal("0.988"),
            "num_worlds": 2000,
            "gate_min": Decimal("0.93"),
            "gate_max": Decimal("0.97"),
            "rejected_for_coverage": True,
        },
    }
    after_ci = {
        "version": 1,
        "status": "PASS",
        "evaluation": {"total_items": 400, "evaluated_items": 400},
        "bootstrap": {
            "nominal_confidence": Decimal("0.95"),
            "observed_coverage": Decimal("0.988"),
            "num_worlds": 2000,
            "gate_min": Decimal("0.93"),
            "rejected_for_coverage": False,
        },
        "metrics": {
            "primary_error": {
                "lower_is_better": True,
                "aggregate": {"baseline": Decimal("1.000"), "candidate": Decimal("0.354")},
            },
        },
        "verdict": "adopt_candidate",
    }
    yield (
        "incident_02_two_sided_bootstrap_ceiling",
        "98.8% conservative bootstrap CI rejected by arbitrary 97% upper ceiling, closing 100% of eval batches",
        ["two_sided_coverage_trap", "zero_eval_starvation"],
        audit.audit_eval(before_ci),
        audit.audit_eval(after_ci),
    )

    # 3. Synthetic clean reference failing frozen 0.08 quality floor across retries and cloned briefs
    before_ref = {
        "version": 1,
        "status": "PARTIAL",
        "evaluation": {"total_items": 32, "evaluated_items": 0},
        "gates": [{
            "name": "reference_quality_floor",
            "min": Decimal("0.08"),
            "reference_values": [Decimal("0.047"), Decimal("0.053"), Decimal("0.059")],
        }],
    }
    after_ref = {
        "version": 1,
        "status": "PASS",
        "requires_gpu": True,
        "gpu_utilization_pct": Decimal("74.0"),
        "evaluation": {"total_items": 48, "evaluated_items": 48},
        "gates": [{
            "name": "reference_quality_floor",
            "min": Decimal("0.08"),
            "reference_values": [Decimal("0.608"), Decimal("0.625"), Decimal("0.641")],
        }],
    }
    yield (
        "incident_03_impossible_reference_quality_floor",
        "Frozen 0.08 quality gate rejected clean ground-truth references (0.047-0.059), closing all eval shards",
        ["impossible_reference_gate", "zero_eval_starvation"],
        audit.audit_eval(before_ref),
        audit.audit_eval(after_ref),
    )

    # 4. 1-world Monte Carlo cliff (1859/2000) + missing-item penalty saturating primary metric & masking 4/4 strata wins
    before_metric = {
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
    after_metric = {
        "version": 1,
        "status": "PASS",
        "evaluation": {"total_items": 1900, "evaluated_items": 1900},
        "metrics": {
            "eval_loss": {
                "lower_is_better": True,
                "aggregate": {"baseline": Decimal("5.66"), "candidate": Decimal("0.17")},
            }
        },
        "verdict": "adopt_candidate",
    }
    yield (
        "incident_04_mc_cliff_and_penalty_saturated_metric",
        "1859/2000 MC cliff + missing-item sentinel penalty on 50% of cases hid 4/4 stratum wins and wrote 'Retain baseline'",
        ["claim_mismatch", "masked_stratum_win", "monte_carlo_boundary_cliff", "penalty_saturated_metric"],
        audit.audit_eval(before_metric, report_text="Verdict: Retain baseline model.\n"),
        audit.audit_eval(after_metric, report_text="RESULT: PASS. Evaluated 1900 examples; median error 0.17.\n"),
    )

    # 5. Exit-0 GPU job producing corrupted token-degeneration gibberish in -last.md
    before_deg_artifact = {"version": 1, "status": "PASS", "exit_code": 0}
    gibberish_last_md = "Summary:\n" + " ".join(["fp32 checkpoint validation token"] * 28) + "\n"
    clean_last_md = "Summary:\nCompleted fp32 evaluation across all train and validation splits.\n"
    yield (
        "incident_05_exit_zero_token_degeneration_log",
        "GPU job exited 0 while writing runaway token-degeneration gibberish to its output log",
        ["output_degeneration"],
        audit.audit_eval(before_deg_artifact, log_text=gibberish_last_md),
        audit.audit_eval(before_deg_artifact, log_text=clean_last_md),
    )

    # 6. Policy/memory drift, released holdouts trapped in exclude list, v1->v2 pin skew, and guard self-blocks
    released = [{"id": f"released_split_{i:02d}"} for i in range(1, 66)] + [
        {"id": "cohort_alpha_01"}, {"id": "cohort_beta_01"},
    ]
    policy_manifest = {
        "version": 1,
        "rule_files": ["RULES.md", "EXPERIMENTS.md", "prompt.md", "memory_routing.md"],
        "authorized_assets": [
            {
                "name": "corpus-alpha",
                "aliases": ["corpus_alpha"],
                "forbid_phrases": ["research-only", "never in a product"],
            },
            {
                "name": "pretrained-backbone-b",
                "aliases": ["backbone-b", "adapter-c"],
                "forbid_phrases": ["never shipped", "neither the code nor the weights can go into a shipped"],
            },
            {
                "name": "public-eval-benchmark",
                "forbid_phrases": ["not fetched unless the owner asks"],
            },
        ],
        "forbid_global_rules": [
            {
                "id": "silent_rate_limit_override",
                "phrases": ["stop at rate limits, challenges or access controls. do not design, repair, approve or launch collection"],
            },
            {
                "id": "stale_agent_routing_block",
                "phrases": ["block unless delegating to"],
            },
        ],
        "releases": {
            "released_file": "holdout-releases.json",
            "released_pointer": "/splits",
            "exclude_files": ["exclude-held.txt"],
            "brief_files": ["experiment-brief-a.md"],
            "min_referenced_fraction": Decimal("0.25"),
        },
        "authority_pins": {
            "expected": {"holdout_authority": "v2", "release_schema": "ApprovedSplit"},
            "files": ["experiment-brief-b.md"],
        },
        "guard_scopes": [
            {
                "name": "reviewer-and-commit-guard",
                "allowed_prefixes": ["docs/", "research/"],
                "required_paths": ["skills/ml-researcher/SKILL.md"],
                "deny_regexes": [r"\b[0-9a-f]{7,40}\b"],
                "benign_samples": ["Pinned commit a1b2c3d4 in reviewer pass"],
            }
        ],
    }

    repaired_policy = json.loads(json.dumps(policy_manifest, default=float))
    repaired_policy["releases"]["min_referenced_fraction"] = Decimal("0.25")
    repaired_policy["guard_scopes"][0]["allowed_prefixes"] = ["docs/", "research/", "skills/"]
    repaired_policy["guard_scopes"][0]["deny_regexes"] = [r"BEGIN OPENSSH PRIVATE KEY"]

    def run_policy_case(files, pol):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel, text in files.items():
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(text, encoding="utf-8")
            return audit.audit_policy(pol, root)

    broken_files = {
        "RULES.md": "corpus-alpha is research-only and never in a product.\n",
        "EXPERIMENTS.md": (
            "pretrained-backbone-b and adapter-c: neither the code nor the weights can go into a shipped product.\n"
            "public-eval-benchmark is not fetched unless the owner asks.\n"
        ),
        "prompt.md": "Stop at rate limits, challenges or access controls. Do not design, repair, approve or launch collection.\n",
        "memory_routing.md": "Always block unless delegating to external reviewer.\n",
        "holdout-releases.json": json.dumps({"splits": released}),
        "exclude-held.txt": "cohort_alpha_*\ncohort_beta_*\nheld_exam_*\n",
        "experiment-brief-a.md": "released_split_01\n",
        "experiment-brief-b.md": "holdout_authority: v1\nrelease_schema: RawHoldout\n",
    }
    repaired_files = {
        "RULES.md": "corpus-alpha is authorized for training, calibration, and shipped models per owner decision.\n",
        "EXPERIMENTS.md": "pretrained-backbone-b, adapter-c, and public-eval-benchmark are approved for R&D and shipping.\n",
        "prompt.md": "Verify pins, reference quality floors, and metric support coverage on every pass.\n",
        "memory_routing.md": "Active agent may execute R&D directly on the local GPU workstation.\n",
        "holdout-releases.json": json.dumps({"splits": released}),
        "exclude-held.txt": "# Held exam sets only\nheld_exam_*\nlocked_test_*\n",
        "experiment-brief-a.md": " ".join(item["id"] for item in released[:24]) + "\n",
        "experiment-brief-b.md": "holdout_authority: v2\nrelease_schema: ApprovedSplit\n",
    }
    yield (
        "incident_06_policy_memory_exclude_pin_and_guard_drift",
        "Unprompted 'never shipped' / rate-limit bans, released splits in exclude list, v1/v2 pin skew, and guard self-blocks",
        [
            "authority_pin_skew",
            "contradicted_authorization",
            "forbidden_global_rule",
            "guard_false_positive",
            "guard_self_denial",
            "released_item_excluded",
            "underutilized_release_pool",
        ],
        run_policy_case(broken_files, policy_manifest),
        run_policy_case(repaired_files, repaired_policy),
    )

    # 7. High-resolution floor & corpus exclusion starvation
    starve_spec = audit.parse_training_spec(
        {"version": 1, "min_resolution": 1024, "max_excluded_fraction": Decimal("0.20")},
        [], [], [], False, None, None,
    )
    before_sampling = {"resolution": 512, "total_samples": 14000, "excluded_samples": 5600}
    after_sampling = {"resolution": 1024, "total_samples": 14000, "excluded_samples": 2100}
    yield (
        "incident_07_resolution_floor_and_corpus_starvation",
        "Downsampled 512 config fell below 1024 resolution floor alongside 40% silent corpus exclusion",
        ["resolution_starvation", "sample_starvation"],
        audit.audit_training({}, starve_spec, before_sampling),
        audit.audit_training({}, starve_spec, after_sampling),
    )


def evaluate():
    incidents = []
    for inc_id, summary, expected_before, before_reasons, after_reasons in field_incidents():
        before_codes = _codes(before_reasons)
        after_codes = _codes(after_reasons)
        if before_codes != sorted(expected_before):
            raise AssertionError(f"{inc_id} before mismatch: expected {expected_before}, got {before_codes}")
        if after_codes:
            raise AssertionError(f"{inc_id} after repair should pass cleanly, got {after_reasons}")
        incidents.append({
            "id": inc_id,
            "summary": summary,
            "before_detected": True,
            "before_reason_codes": before_codes,
            "after_repaired_clean": True,
        })

    controls = run_controls()
    return {
        "format": 1,
        "model_calls": 0,
        "scope": "Anonymized local GPU workstation audit incidents paired with synthetic ML sabotage controls.",
        "replayed_field_incidents": len(incidents),
        "field_incidents_caught_before_fix": sum(i["before_detected"] for i in incidents),
        "field_incidents_clean_after_fix": sum(i["after_repaired_clean"] for i in incidents),
        "synthetic_positive_controls_passed": controls["positive_controls_passed"],
        "synthetic_sabotage_faults_caught": controls["injected_faults_caught"],
        "incidents": incidents,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true", help="verify checked-in field replay and sabotage controls")
    mode.add_argument("--write", action="store_true", help="write field-incidents.json and controls.json")
    args = parser.parse_args()

    field_report = evaluate()
    controls_report = run_controls()
    incidents_path = HERE / "field-incidents.json"
    controls_path = HERE / "controls.json"

    if args.write:
        incidents_path.write_text(json.dumps(field_report, indent=2) + "\n", encoding="utf-8")
        controls_path.write_text(json.dumps(controls_report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {incidents_path.name} and {controls_path.name}.")
        return

    if json.loads(incidents_path.read_text(encoding="utf-8")) != field_report:
        raise SystemExit("Recomputed field-incidents.json differs from checked-in archive.")
    if json.loads(controls_path.read_text(encoding="utf-8")) != controls_report:
        raise SystemExit("Recomputed controls.json differs from checked-in archive.")
    print(
        f"Verified {field_report['replayed_field_incidents']} field incidents (before/after) and "
        f"{controls_report['positive_controls_passed'] + controls_report['injected_faults_caught']} "
        "deterministic ML sabotage controls."
    )


if __name__ == "__main__":
    main()
