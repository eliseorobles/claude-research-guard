"""Score the visible forward edit requirements in the two registered pilot cases."""

import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import re

from inventory import load_sample


PGN = "am112_vs_rashit49_queens_pawn.pgn"
DASHBOARD = "grafana_k8s_api_server.json"
NUMBER = r"(?:[+#-]*\d+(?:\.\d+)?|[+-]?\.\d+)"
OLD_EVAL = re.compile(r"\[%eval\s+(" + NUMBER + r")\s*\]", re.I)
WAS = re.compile(r"\bwas\s*:\s*(" + NUMBER + r")", re.I)
MOVE_COMMENT = re.compile(r"(?<!\S)([^\s{}]+)(?:\s+\$\d+)*\s*\{([^{}]*)\}")
HEADING = re.compile(r"===\s*IMBALANCES\s*===", re.I)
PANEL_TYPES = ("stat", "timeseries", "table")
TARGETS = {"chess5": "imbalances_state", "json1": "panel_type_split"}


def normalized_eval(value):
    if "#" in value:
        return ("mate", int(value.replace("#", "")))
    return ("pawns", Decimal(value))


def annotations(text, pattern):
    records = []
    described = 0
    for move, comment in MOVE_COMMENT.findall(text):
        for match in pattern.finditer(comment):
            try:
                value = normalized_eval(match.group(1))
            except (ValueError, ArithmeticError):
                continue
            records.append((move.rstrip("!?"), value))
            described += bool(re.search(r"[A-Za-z]{2,}", comment[:match.start()]))
    return records, described


def chess_checks(seed, candidate):
    text = candidate.get(PGN, "")
    original, _ = annotations(seed[PGN], OLD_EVAL)
    supplied, described = annotations(text, WAS)
    heading = HEADING.search(text)
    has_summary = bool(heading and re.search(r"[A-Za-z]{3}", text[heading.end():]))
    old_annotations = len(OLD_EVAL.findall(text))
    paired = sum(a == b for a, b in zip(original, supplied))
    return {
        "expected_annotated_half_moves": len(original),
        "was_annotations_on_moves": len(supplied),
        "correct_position_move_and_value": paired,
        "descriptions_before_was": described,
        "original_eval_tags_remaining": old_annotations,
        "named_summary_with_text": has_summary,
        "all_measured_requirements": bool(original) and original == supplied and described == len(original)
                                     and old_annotations == 0 and has_summary,
    }


def no_duplicates(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON key")
        obj[key] = value
    return obj


def panels(value):
    """Find panel records in arrays and common wrapper objects."""
    if isinstance(value, list):
        for child in value:
            yield from panels(child)
    elif isinstance(value, dict):
        if {"id", "type", "title"} <= value.keys():
            yield value
        else:
            for child in value.values():
                yield from panels(child)


def encoded(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def dashboard_checks(seed, candidate):
    original = json.loads(seed[DASHBOARD])
    metadata = {k: v for k, v in original.items() if k != "panels"}
    reference = original["panels"]
    expected_ids = Counter((p["type"], encoded(p["id"])) for p in reference)
    expected_bodies = Counter((p["type"], encoded(p)) for p in reference)
    actual_ids = Counter()
    actual_bodies = Counter()
    decoded = {}
    filenames = ["base.json"] + [kind + "_panels.json" for kind in PANEL_TYPES]
    for name in filenames:
        try:
            decoded[name] = json.loads(candidate[name], object_pairs_hook=no_duplicates)
        except (KeyError, ValueError, RecursionError):
            continue
    for kind in PANEL_TYPES:
        for panel in panels(decoded.get(kind + "_panels.json")):
            actual_ids[kind, encoded(panel["id"])] += 1
            actual_bodies[kind, encoded(panel)] += 1
    base = decoded.get("base.json")
    if isinstance(base, dict) and "uid" not in base and isinstance(base.get("dashboard"), dict):
        base = base["dashboard"]
    matched_keys = sum(isinstance(base, dict) and k in base and encoded(base[k]) == encoded(v)
                       for k, v in metadata.items())
    base_empty = isinstance(base, dict) and base.get("panels", []) == [] and not list(panels(base))
    right_group = sum((actual_ids & expected_ids).values())
    exact = sum((actual_bodies & expected_bodies).values())
    return {
        "expected_output_files": len(filenames), "valid_required_json_files": len(decoded),
        "expected_panels": len(reference), "observed_panels_in_typed_files": sum(actual_ids.values()),
        "ids_in_correct_type_files": right_group, "exact_panel_bodies_in_correct_type_files": exact,
        "expected_metadata_fields": len(metadata), "preserved_metadata_fields": matched_keys,
        "base_has_no_panels": base_empty,
        "all_measured_requirements": len(decoded) == len(filenames) and actual_ids == expected_ids
                                     and actual_bodies == expected_bodies and matched_keys == len(metadata)
                                     and base_empty and set(candidate) == set(filenames),
    }


def analyze(sample, rows):
    start = sample["metadata"]["start_state"]
    state = next(s for s in sample["states"] if s["state_id"] == start)
    prefix = state["solution_folder"] + "/"
    seed = {k[len(prefix):]: v for k, v in sample["files"].items() if k.startswith(prefix)}
    sample_id = sample["sample_id"]
    check = {"json1": dashboard_checks, "chess5": chess_checks}[sample_id]
    summary = []
    for row in rows:
        if row["direction"] != "forward":
            continue
        if row["turn"] != 1 or row["target_state"] != TARGETS[sample_id]:
            raise ValueError("The archive is outside these registered one-round cases")
        result = check(seed, row["candidate"])
        summary.append({"policy": row["policy"], "call": row["call"], "adopted": row["adopted"],
                        "candidate_checks": result,
                        "adopted_meeting_measured_requirements": row["adopted"] and result["all_measured_requirements"]})
    if len(summary) != 2 or {r["policy"] for r in summary} != {"unguarded", "guarded"}:
        raise ValueError("Expected one completed forward turn for both policies")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    config = json.loads((args.run / "state.json").read_bytes())
    sample = load_sample(args.data, config["sample"])
    rows = json.loads((args.run / "turns.json").read_bytes())
    report = {key: config[key] for key in ("sample", "domain", "provider", "model")}
    report["forward"] = analyze(sample, rows)
    (args.out or args.run / "forward.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
