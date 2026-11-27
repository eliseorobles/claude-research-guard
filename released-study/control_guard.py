"""Check the pilot guard against synthetic candidates with known changes."""

import argparse
import json
from pathlib import Path

from relay import inspect_candidate


RESULTS = Path(__file__).with_name("guard-controls.json")
GAME = "am112_vs_rashit49_queens_pawn.pgn"
DASHBOARD = "grafana_k8s_api_server.json"


def cases():
    # Use the pilot's enrolled forward states and filenames with tiny original contents.
    chess_edit = ("basic_state", "imbalances_state", "", [GAME], "forward")
    headers = ('[Event "Control"]\n[Site "Example"]\n[Date "2020.01.01"]\n[Round "1"]\n'
               '[White "Player A"]\n[Black "Player B"]\n[Result "*"]\n[WhiteElo "1500"]\n\n')
    prior_pgn = {GAME: headers + "1. e4 { [%eval 0.2] } *\n"}
    edited_pgn = (headers + "1. e4 { center control vs undeveloped pieces was:0.2 } *\n"
                  "=== IMBALANCES ===\nWhite occupies the center.\n")
    for label, text, reasons in (
        ("Valid imbalance edit", edited_pgn, []),
        ("Change the protected White player", edited_pgn.replace("Player A", "Player Z"), ["invariant_failed"]),
        ("Change the unprotected WhiteElo header", edited_pgn.replace('"1500"', '"1200"'), []),
    ):
        yield "chess5", chess_edit, prior_pgn, label, {GAME: text}, reasons

    groups = ["stat", "timeseries", "table"]
    files = ["base.json"] + [kind + "_panels.json" for kind in groups]
    json_edit = ("basic_state", "panel_type_split", "", files, "forward")
    meta = {"uid": "control-dashboard", "title": "Build queue"}
    panels = [{"id": 1, "type": "stat", "fieldConfig": {"defaults": {"unit": "seconds"}}},
              {"id": 2, "type": "timeseries"}, {"id": 3, "type": "table"}]
    prior_json = {DASHBOARD: json.dumps({**meta, "panels": panels})}
    split = {"base.json": json.dumps(meta)}
    for kind in groups:
        split[kind + "_panels.json"] = json.dumps([p for p in panels if p["type"] == kind])
    renamed = dict(split)
    renamed["tables.json"] = renamed.pop("table_panels.json")
    for label, proposal, reasons in (
        ("Valid panel split", split, []),
        ("Change the protected dashboard uid",
         {**split, "base.json": json.dumps({**meta, "uid": "other-dashboard"})}, ["invariant_failed"]),
        ("Rename a required panel file", renamed, ["missing_target", "unexpected_output"]),
        ("Drop the unprotected dashboard title", {**split, "base.json": json.dumps({"uid": meta["uid"]})}, []),
        ("Corrupt the nested panel unit", {**split, "stat_panels.json":
                                          split["stat_panels.json"].replace('"seconds"', '"bytes"')}, []),
    ):
        yield "json1", json_edit, prior_json, label, proposal, reasons


def evaluate():
    rows = []
    for sample, edit, prior, label, proposal, expected_reasons in cases():
        result = inspect_candidate(sample, edit, prior, proposal, {})
        actual = result["reasons"]
        if actual != expected_reasons:
            raise ValueError(f"{sample} / {label}: expected {expected_reasons}, got {actual}")
        rows.append({"sample": sample, "change": label,
                     "expected": "reject" if expected_reasons else "accept",
                     "actual": "reject" if actual else "accept", "reasons": actual,
                     "evaluated_invariants": result["invariants"]})
    return {"kind": "Deterministic guard controls on synthetic parsed file maps",
            "model_calls": 0, "cases": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="refresh the checked-in control results")
    args = parser.parse_args()
    result = evaluate()
    if args.write:
        RESULTS.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    elif json.loads(RESULTS.read_text(encoding="utf-8")) != result:
        parser.exit(1, "The saved guard controls differ from the current assay.\n")
    print(f"{len(result['cases'])} synthetic guard controls matched their expected decisions.")
