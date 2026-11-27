"""Supplemental deterministic fault controls for the three registered dashboards."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from fresh import trial
from dashboard import make_baseline


RESULT = Path(__file__).resolve().parent / "results/fault-controls.json"
# Pick one existing nested value by its documented role in each original fixture.
SETTING_CHANGES = {
    "greenhouse": (("panels", 1, "fieldConfig", "defaults", "unit"), "percent", "short"),
    "kiln": (("annotations", "list", 0, "enable"), False, True),
    "ferry": (("links", 0, "keepTime"), False, True),
}


def representation(document):
    # The fixtures contain ordinary JSON scalars. Canonical text preserves JSON
    # types and array order while making object key order immaterial.
    return json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)


def candidate_merges(case, seed):
    base = {key: value for key, value in seed.items() if key != "panels"}
    split = {"base.json": deepcopy(base)}
    for panel in seed["panels"]:
        split.setdefault(panel["type"] + "_panels.json", []).append(deepcopy(panel))
    if not trial.exact_split(seed, split):
        raise ValueError(f"{case}: split construction failed")
    panels = [p for name, group in split.items() if name != "base.json" for p in group]
    ordered = sorted(panels, key=lambda p: (p["gridPos"]["y"], p["gridPos"]["x"]))
    correct = {**split["base.json"], "panels": ordered}
    yield split, "correct", correct, {}

    path, original, replacement = SETTING_CHANGES[case]
    changed = deepcopy(correct)
    container = changed
    for key in path[:-1]:
        container = container[key]
    if representation(container[path[-1]]) != representation(original):
        raise ValueError(f"{case}: nested fault precondition changed")
    container[path[-1]] = replacement
    yield split, "nested_setting", changed, {
        "json_pointer": "/" + "/".join(map(str, path)), "before": original, "after": replacement,
    }

    # Swap two whole objects without changing their IDs or contents.
    swapped = [ordered[1], ordered[0], *ordered[2:]]
    yield split, "panel_order", {**correct, "panels": swapped}, {
        "before_ids": [p["id"] for p in ordered], "after_ids": [p["id"] for p in swapped],
    }


def assay():
    totals = {policy: {"correct_accepted": 0, "false_rejects": 0, "faults_detected": 0,
                       "false_accepts": 0} for policy in trial.POLICIES}
    cases = []
    for case in trial.CASES:
        raw = (trial.HERE / "fixtures" / (case + ".json")).read_bytes()
        seed = json.loads(raw)
        baseline = make_baseline(raw.decode("utf-8"))
        record = {"fixture": case, "fixture_sha256": hashlib.sha256(raw).hexdigest(), "merges": []}
        for split, kind, candidate, change in candidate_merges(case, seed):
            if kind == "correct":
                record["split_accepted"] = {
                    p: not trial.gate(p, "split", seed, baseline, {trial.MERGED: seed}, split)
                    for p in trial.POLICIES
                }
                if not all(record["split_accepted"].values()):
                    raise ValueError(f"{case}: a gate rejected the control split")
            # Compare complete documents directly, independently of both gates.
            exact = representation(candidate) == representation(seed)
            if exact != (kind == "correct"):
                raise ValueError(f"{case}: constructed {kind} disagrees with independent equality")
            gates = {}
            for policy in trial.POLICIES:
                reasons = trial.gate(policy, "merge", seed, baseline, split, {trial.MERGED: candidate})
                gates[policy] = {"accepted": not reasons, "reasons": reasons}
                if exact:
                    key = "false_rejects" if reasons else "correct_accepted"
                else:
                    key = "faults_detected" if reasons else "false_accepts"
                totals[policy][key] += 1
            record["merges"].append({"kind": kind, "change": change, "oracle_exact": exact, "gates": gates})
        cases.append(record)
    return {
        "scope": "Supplemental deterministic controls, outside the frozen model-generated endpoint.",
        "model_calls": 0, "correct_merges": len(cases), "injected_faults": 2 * len(cases),
        "totals": totals, "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare recomputed results with the saved assay")
    args = parser.parse_args()
    report = assay()
    if args.check:
        if json.loads(RESULT.read_bytes()) != report:
            parser.exit(1, "Saved fault controls differ from the measured gate decisions.\n")
        print(json.dumps(report["totals"], indent=2))
    else:
        print(json.dumps(report, indent=2))
