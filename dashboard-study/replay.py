"""Re-evaluate the five published Grafana edit pairs without a provider."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "released-study"))
sys.path.insert(0, str(ROOT / "skills/research-guard/scripts"))
import dashboard
import evidence
import forward
import inventory
import relay

LANES = ("agy", "kimi", "qwen", "luna", "opus")
FILE = forward.DASHBOARD


def changed_paths(before, after, path=""):
    """List JSON Pointers to differing metadata; report array size changes at the array."""
    if type(before) != type(after):
        return [path]
    if isinstance(before, dict):
        result = []
        for key in sorted(before.keys() | after.keys()):
            pointer = path + "/" + key.replace("~", "~0").replace("/", "~1")
            if key in before and key in after:
                result.extend(changed_paths(before[key], after[key], pointer))
            else:
                result.append(pointer)
        return result
    if isinstance(before, list):
        if len(before) != len(after):
            return [path]
        return [item for i, (a, b) in enumerate(zip(before, after))
                for item in changed_paths(a, b, path + "/" + str(i))]
    return [] if before == after else [path]


def audit_merge(seed, proposal):
    if set(proposal) != {FILE}:
        return {"valid": False, "problem": "missing or extra files"}
    try:
        observed = json.loads(proposal[FILE], object_pairs_hook=forward.no_duplicates)
    except (ValueError, RecursionError):
        return {"valid": False, "problem": "malformed JSON or duplicate keys"}
    reference = json.loads(seed[FILE])
    if not isinstance(observed, dict) or not isinstance(observed.get("panels"), list):
        return {"valid": False, "problem": "invalid dashboard or panels array"}
    reference_metadata = {k: v for k, v in reference.items() if k != "panels"}
    observed_metadata = {k: v for k, v in observed.items() if k != "panels"}
    differences = changed_paths(reference_metadata, observed_metadata)
    expected_ids = [p["id"] for p in reference["panels"]]
    observed_ids = [p.get("id") if isinstance(p, dict) else None for p in observed["panels"]]
    by_content = Counter(forward.encoded(p) for p in reference["panels"])
    observed_content = Counter(forward.encoded(p) for p in observed["panels"])
    return {"valid": forward.encoded(reference) == forward.encoded(observed),
            "changed_metadata_paths": differences, "all_panel_objects_preserved": by_content == observed_content,
            "panel_order_matches": expected_ids == observed_ids,
            **({"expected_panel_ids": expected_ids, "observed_panel_ids": observed_ids}
               if expected_ids != observed_ids else {})}


def audit_split(seed, proposal):
    result = forward.dashboard_checks(seed, proposal)
    fields_match = False
    explicit_order_valid = True
    try:
        base = json.loads(proposal["base.json"], object_pairs_hook=forward.no_duplicates)
        original = json.loads(seed[FILE])
        reference_fields = {k: v for k, v in original.items() if k != "panels"}
        if isinstance(base, dict):
            split_fields = {k: v for k, v in base.items() if k not in ("panels", "panel_order")}
            fields_match = forward.encoded(reference_fields) == forward.encoded(split_fields)
            if "panel_order" in base:
                explicit_order_valid = forward.encoded(base["panel_order"]) == forward.encoded(
                    [p["id"] for p in original["panels"]])
    except (KeyError, ValueError, RecursionError):
        pass
    return {"valid": result["all_measured_requirements"] and fields_match and explicit_order_valid,
            "exact_panels_in_type_files": result["exact_panel_bodies_in_correct_type_files"],
            "metadata_fields_preserved": result["preserved_metadata_fields"],
            "metadata_matches": fields_match, "order_hint_absent_or_correct": explicit_order_valid}


def proposed_decision(phase, baseline, candidate, old_reasons):
    if phase == "split":
        reasons = dashboard.check_split(baseline, candidate)
    elif set(candidate) == {FILE}:
        reasons = dashboard.check_merged(baseline, candidate[FILE])
    else:
        reasons = ["files_changed: expected the merged dashboard filename"]
    return list(dict.fromkeys([*old_reasons, *reasons]))


def follow(proposals, prompt_hash, seed):
    """Advance only when an actual saved reply belongs to the policy's exact input."""
    current = seed
    last_accepted = "original_dashboard"
    trace = []
    delivered = False
    official_score = None
    for entry in proposals:
        turn = entry["turn"]
        if prompt_hash(turn, current) != entry["prompt_sha256"]:
            trace.append({"turn": turn, "phase": entry["phase"], "status": "unobserved_after_divergence"})
            return {"turns": trace, "last_observed_artifact": last_accepted, "merged_dashboard_delivered": None,
                    "delivered_reconstruction_score": None}
        accepted = entry["baseline_aware"]["accepted"]
        trace.append({"turn": turn, "phase": entry["phase"], "status": "accepted" if accepted else "held"})
        if accepted:
            current = entry["candidate"]
            last_accepted = "accepted_split" if entry["phase"] == "split" else "merged_dashboard"
            if entry["phase"] == "merge":
                delivered = True
                official_score = entry["candidate_reconstruction_score"]
    return {"turns": trace, "last_observed_artifact": last_accepted, "merged_dashboard_delivered": delivered,
            "delivered_reconstruction_score": official_score}


def evaluate_case(data, path):
    source = path.read_bytes()
    record = json.loads(source)
    if record["config"]["sample"] != "json1" or record["lane"] != path.parent.name:
        raise ValueError("Unexpected recorded case.")
    if evidence.verify(data, record) != "complete":
        raise ValueError("A completed case is required.")
    sample = inventory.load_sample(data, "json1")
    seed = relay.from_folder(sample, "basic_state")
    distractors = relay.from_folder(sample, "distractor_context")
    baseline = dashboard.make_baseline(seed[FILE])
    schedule_seed = record["config"]["seed"]
    edits = relay.schedule(sample, 1, schedule_seed)
    template = relay.template()

    def prompt_hash(turn, current):
        prompt = relay.prompt_for(current, distractors, edits[turn - 1], template, "json1", schedule_seed, turn)
        return relay.digest(prompt)

    turns = sorted((t for t in record["public"]["turns"] if t["policy"] == "guarded"), key=lambda t: t["turn"])
    calls = {c["id"]: c for c in record["public"]["calls"]}
    replies = {r["id"]: r["response"] for r in record["responses"]}
    if [t["turn"] for t in turns] != [1, 2] or len(replies) != 2:
        raise ValueError("Expected the two saved proposals from this registered pair.")
    inverse = next(t for t in record["inverse"]["inverse_turns"] if t["policy"] == "guarded")
    prior = seed
    proposals = []
    for step in turns:
        turn, call_id = step["turn"], step["call"]
        phase = "split" if turn == 1 else "merge"
        call = calls[call_id]
        if prompt_hash(turn, prior) != call["prompt_sha256"]:
            raise ValueError("Historical input does not match the saved reply.")
        candidate = relay.parse_context_string(replies[call_id])
        old_reasons = relay.inspect_candidate("json1", edits[turn - 1], prior, candidate, distractors)["reasons"]
        if old_reasons != step["reasons"] or bool(old_reasons) == step["adopted"]:
            raise ValueError("Historical gate decision differs from verified archive.")
        new_reasons = proposed_decision(phase, baseline, candidate, old_reasons)
        audit = audit_split(seed, candidate) if phase == "split" else audit_merge(seed, candidate)
        entry = {"turn": turn, "phase": phase, "call": call_id, "prompt_sha256": call["prompt_sha256"],
                 "response_sha256": call["response_sha256"], "candidate": candidate, "reference_audit": audit,
                 "original": {"accepted": not old_reasons, "reasons": old_reasons},
                 "baseline_aware": {"accepted": not new_reasons, "reasons": new_reasons}}
        if phase == "merge":
            entry["candidate_reconstruction_score"] = inverse["candidate"]["metrics"]["score"]
        proposals.append(entry)
        if step["adopted"]:
            prior = candidate

    simulated = follow(proposals, prompt_hash, seed)
    for entry in proposals:
        del entry["candidate"]
    delivered = turns[-1]["adopted"]
    return {"lane": record["lane"], "model": record["config"]["model"], "archive": str(path.relative_to(ROOT)),
            "archive_sha256": hashlib.sha256(source).hexdigest(), "saved_proposals": proposals,
            "original_outcome": {"merged_dashboard_delivered": delivered,
                                 "delivered_reconstruction_score": inverse["retained"]["metrics"]["score"] if delivered else None},
            "baseline_aware_outcome": simulated}


def summarize(cases):
    proposals = [p for case in cases for p in case["saved_proposals"]]
    counts = {}
    for policy in ("original", "baseline_aware"):
        counts[policy] = {
            "valid_accepted": sum(p["reference_audit"]["valid"] and p[policy]["accepted"] for p in proposals),
            "valid_held": sum(p["reference_audit"]["valid"] and not p[policy]["accepted"] for p in proposals),
            "defective_held": sum(not p["reference_audit"]["valid"] and not p[policy]["accepted"] for p in proposals),
            "defective_accepted": sum(not p["reference_audit"]["valid"] and p[policy]["accepted"] for p in proposals),
        }
    return counts


def delivery_totals(cases):
    totals = {}
    for policy in ("original", "baseline_aware"):
        outcomes = [case[policy + "_outcome"]["merged_dashboard_delivered"] for case in cases]
        totals[policy] = {
            "merged_dashboards_delivered": sum(done is True for done in outcomes),
            "reference_matching_merges_delivered": sum(
                done is True and case["saved_proposals"][-1]["reference_audit"]["valid"]
                for case, done in zip(cases, outcomes)),
            "observed_cases_without_merge_delivery": sum(done is False for done in outcomes),
            "delivery_unobserved_after_divergence": sum(done is None for done in outcomes),
        }
    return totals


def run(data):
    cases = [evaluate_case(data, ROOT / "released-study/results" / lane / "json1.json") for lane in LANES]
    return {"format": 1, "sample": "json1", "data_sha256": inventory.DATA_SHA256,
            "new_model_calls": 0, "editor_repair_calls": 0, "model_lanes": len(cases),
            "saved_proposals": sum(len(c["saved_proposals"]) for c in cases),
            "proposal_decisions": summarize(cases), "model_delivery": delivery_totals(cases), "cases": cases}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True, help="pinned Microsoft delegate52.jsonl")
    result = cli.add_mutually_exclusive_group()
    result.add_argument("--out", type=Path)
    result.add_argument("--verify", type=Path)
    args = cli.parse_args()
    replay = run(args.data)
    if args.verify:
        if json.loads(args.verify.read_bytes()) != replay:
            cli.exit(1, "Saved result differs from recomputation.\n")
        print(f"Verified {replay['saved_proposals']} proposals across {replay['model_lanes']} model lanes.")
    elif args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(replay, indent=2) + "\n", encoding="utf-8")
    else:
        print(json.dumps(replay, indent=2))


if __name__ == "__main__":
    main()
