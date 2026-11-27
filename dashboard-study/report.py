"""Regenerate the before/after table from saved decisions and fresh call receipts."""
import argparse
from collections import Counter
import json
from pathlib import Path

from fresh.trial import CASES, MODELS, POLICIES, trial

HERE = Path(__file__).resolve().parent


def completion(row):
    if row["completed_round_trip"]:
        return "exact round trip"
    return {
        "split_request_failed": "split request failed",
        "split_held_inverse_skipped": "held split",
        "merge_request_failed": "merge request failed",
        "merge_held": "held merge",
        "merge_adopted": "inexact round trip",
    }[row["status"]]


def metrics(rows):
    result = Counter()
    for row in rows:
        for step in ("split", "merge"):
            accepted, exact = row[step + "_adopted"], row[step + "_exact"]
            if accepted is None or exact is None:
                continue
            result["observed_proposals"] += 1
            result[("valid_" if exact else "defective_") + ("accepted" if accepted else "held")] += 1
        result["completed"] += row["completed_round_trip"]
        if row["merge_adopted"] and not row["merge_exact"]:
            result["damaged_deliveries"] += 1
    return result


def generate():
    saved = json.loads((HERE / "results/saved.json").read_bytes())
    cases = []
    rows = {policy: [] for policy in POLICIES}
    requests = successes = 0
    balance_cost = 0
    for lane in MODELS:
        for case in CASES:
            src = Path("fresh", "results", lane, case)
            record = trial(case, lane, HERE / src, live=False)
            requests += len(record["calls"])
            for call in record["calls"]:
                if call["status"] == "ok":
                    successes += 1
                    balance_cost += call["balance_cost_usd"]
            for policy in POLICIES:
                rows[policy].append(record["arms"][policy])
            old, new = [completion(record["arms"][p]) for p in POLICIES]
            cases.append(f"| [{case}]({src.as_posix()}/trial.json) | {lane.title()} | {old} | {new} |")
    fresh = [metrics(rows[p]) for p in POLICIES]
    old, new = [saved["proposal_decisions"][p] for p in ("original", "baseline_aware")]
    delivery = saved["model_delivery"]
    text = ["# Dashboard guard results", "",
            "The saved set contains the five original model trajectories on one released dashboard. The fresh set "
            "contains three new dashboards edited by both Kimi K3.1 Pro and Qwen4 Max. The old and new guards "
            "judge the same reply when they see the same inputs. These are paired decisions on the available "
            "proposals. Each dashboard–model combination was run once.", "",
            "| Outcome | Saved · original | Saved · new | Fresh · original | Fresh · new |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for key, label in (("valid_accepted", "Valid proposals accepted"), ("valid_held", "Valid proposals held"),
                       ("defective_accepted", "Defective proposals accepted"), ("defective_held", "Defective proposals held")):
        text.append(f"| {label} | {old[key]} | {new[key]} | {fresh[0][key]} | {fresh[1][key]} |")
    old_exact = delivery["original"]["reference_matching_merges_delivered"]
    new_exact = delivery["baseline_aware"]["reference_matching_merges_delivered"]
    text.extend([f"| Exact round trips delivered | {old_exact}/5 | {new_exact}/5 | "
                 f"{fresh[0]['completed']}/6 | {fresh[1]['completed']}/6 |",
                 "", "Accepting a valid split and accepting an exact merge are separate decisions. A blocked "
                 "merge leaves its valid split available for correction. A withheld or unobserved inverse earns "
                 "no completed round-trip credit. [Saved per-proposal audit](results/saved.json)", "",
                 "## Fresh cases", "", "| Fixture and full transcript | Editor | Original guard | New guard |",
                 "| --- | --- | --- |", *cases, "",
                 f"The fresh run used {requests} editor calls, {successes} of which returned verified "
                 f"Go subscription receipts. Total balance charges were ${balance_cost:.2f}. The saved replay used "
                 "no model calls. Fresh merge instructions included a way to recover the order from the grid "
                 "when a split omitted the order list. This makes the fresh task easier to invert than the historical "
                 "one. [Protocol and fixtures](fresh/) · [Guard and reproduction instructions](README.md)", ""])
    controls = json.loads((HERE / "results/fault-controls.json").read_text(encoding="utf-8"))
    old_control, new_control = [controls["totals"][p] for p in POLICIES]
    denominator = controls["injected_faults"]
    text.extend(["## Supplemental injected faults", "",
                 f"The original guard caught {old_control['faults_detected']}/{denominator} deliberately altered merges. "
                 f"The new guard caught {new_control['faults_detected']}/{denominator}. Both accepted all three clean controls. "
                 "One nested setting and one global panel order were changed independently on each new fixture. "
                 "These deliberate faults are reported separately from the live cases. "
                 "[Changed values, permutations and decisions](results/fault-controls.json)", ""])
    return "\n".join(text)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    table = generate()
    path = HERE / "RESULTS.md"
    if args.check:
        if table != path.read_text(encoding="utf-8"):
            cli.exit(1, "Published table differs from replay.\n")
        print("Verified fresh transcripts and published before/after table.")
    else:
        path.write_text(table, encoding="utf-8")
