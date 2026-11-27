"""Regenerate and grade deterministic recovery of the four blocked Grafana proposals."""
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "released-study"))
sys.path.insert(0, str(ROOT / "skills/research-guard/scripts"))
import dashboard
import forward
import relay

FILE = "grafana_k8s_api_server.json"
BLOCKED = {"agy", "kimi", "qwen", "luna"}
CONTROL = "opus"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def utf8(text):
    return text.encode("utf-8")


def encoded_report(value):
    return utf8(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate object key")
        result[key] = value
    return result


def finite_only(token):
    raise ValueError(f"Non-finite JSON number {token!r}")


def read_document(text):
    return json.loads(text, object_pairs_hook=unique_object, parse_int=Decimal,
                      parse_float=Decimal, parse_constant=finite_only)


def equal(a, b):
    """Compare full parsed JSON trees without using the guard or its fingerprints."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def canonical_number(value):
    if value.is_zero():
        return "0"
    sign, digits, exponent = value.as_tuple()
    coefficient = "".join(str(digit) for digit in digits).rstrip("0")
    adjusted = len(digits) + exponent - 1
    if -6 <= adjusted <= 20:
        split = adjusted + 1
        if split <= 0:
            out = "0." + "0" * -split + coefficient
        elif split >= len(coefficient):
            out = coefficient + "0" * (split - len(coefficient))
        else:
            out = coefficient[:split] + "." + coefficient[split:]
    else:
        mantissa = coefficient[0] + ("." + coefficient[1:] if len(coefficient) > 1 else "")
        out = mantissa + "e" + str(adjusted)
    return ("-" if sign else "") + out


def canonical(value):
    if isinstance(value, dict):
        return "{" + ",".join(canonical(k) + ":" + canonical(value[k]) for k in sorted(value)) + "}"
    if isinstance(value, list):
        return "[" + ",".join(canonical(v) for v in value) + "]"
    if isinstance(value, Decimal):
        return canonical_number(value)
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def measure(ref_text, text):
    reference, observed = read_document(ref_text), read_document(text)
    reference_panels, panels = reference["panels"], observed["panels"]
    # This fixed fixture uses unique, integral panel IDs; canonical keys keep JSON types distinct.
    index = {canonical(p["id"]): p for p in panels}
    expected_order = [canonical(p["id"]) for p in reference_panels]
    actual_order = [canonical(p["id"]) for p in panels]
    metadata = set(reference) - {"panels"}
    return {
        "semantic_equal": equal(reference, observed), "byte_equal": text == ref_text,
        "canonical_sha256": sha(utf8(canonical(observed))), "raw_sha256": sha(utf8(text)),
        "raw_bytes": len(utf8(text)), "metadata_fields": len(observed.keys() - {"panels"}),
        "matching_reference_metadata_fields": sum(k in observed and equal(reference[k], observed[k]) for k in metadata),
        "panels": len(panels), "exact_panels_by_id": sum(
            equal(p, index.get(canonical(p["id"]))) for p in reference_panels),
        "panel_order_equal": expected_order == actual_order,
    }


def archive_inputs(lane, pin):
    path = ROOT / "released-study/results" / lane / "json1.json"
    require(pin["archive"] == path.relative_to(ROOT).as_posix(), "Unexpected archive location.")
    contents = path.read_bytes()
    require(sha(contents) == pin["archive_sha256"], "Historical archive digest differs.")
    record = json.loads(contents)
    require(record["status"] == "complete" and record["lane"] == lane and record["config"]["sample"] == "json1",
            "Unexpected historical case.")
    calls = record["public"]["calls"]
    responses = {r["id"]: r["response"] for r in record["responses"]}
    require(len(calls) == len(responses) == len(pin["turns"]) == 2, "Expected two recorded calls.")
    outputs = []
    for turn, (call, expected) in enumerate(zip(calls, pin["turns"]), 1):
        require(set(expected) == {"turn", "id", "prompt_sha256", "response_sha256"}, "Incomplete historical call pin.")
        require(call["turn"] == turn and {k: call[k] for k in expected} == expected, "Historical call pin differs.")
        reply = responses[call["id"]]
        require(sha(utf8(reply)) == call["response_sha256"], "Saved final reply differs.")
        documents = relay.parse_context_string(reply)
        rows = [r for r in record["public"]["turns"] if r["turn"] == turn]
        require({r["policy"] for r in rows} == {"guarded", "unguarded"} and len(rows) == 2 and
                all(r["call"] == call["id"] and r["candidate_sha256"] == relay.digest(documents) and
                    r["adopted"] and r["retained_sha256"] == relay.digest(documents) for r in rows),
                "Parsed reply does not match both recorded policy states.")
        outputs.append(documents)
    require(set(outputs[1]) == {FILE}, "Saved merge returned unexpected files.")
    return record, outputs[0], outputs[1][FILE]


def apply_recovery(manifest, split, failed):
    """The only call producing a repaired dashboard takes the manifest and verified split."""
    require(dashboard.check_split(manifest, split) == [], "Split fails fingerprint verification.")
    if not failed:
        return None
    repaired = dashboard.recover_merged(manifest, split)
    require(dashboard.check_merged(manifest, repaired) == [], "Recovered output fails the merge guard.")
    return repaired


def evaluate(data=None):
    pins = json.loads((HERE / "inputs.json").read_bytes())
    require(set(pins["lanes"]) == BLOCKED | {CONTROL}, "Unexpected lanes.")
    reference_bytes = (HERE / "reference.json").read_bytes()
    require(sha(reference_bytes) == pins["reference_sha256"], "Frozen reference bytes differ.")
    ref = reference_bytes.decode("utf-8")
    manifest_bytes = (HERE / "baseline.json").read_bytes()
    require(sha(manifest_bytes) == pins["baseline_sha256"], "Frozen baseline bytes differ.")
    manifest = json.loads(manifest_bytes)
    require(manifest == dashboard.make_baseline(ref), "Baseline differs from the snapshot of accepted input.")
    if data is not None:
        import evidence
        import inventory
        import scoring
        require(inventory.DATA_REVISION == pins["dataset_revision"] and inventory.DATA_SHA256 == pins["dataset_sha256"]
                and scoring.UPSTREAM_COMMIT == pins["scorer_revision"], "Upstream revision pin differs.")
        sample = inventory.load_sample(data, pins["sample"])
        require(relay.from_folder(sample, "basic_state") == {FILE: ref}, "Reference differs from the pinned release.")

    reference_measurement = measure(ref, ref)
    outputs, lanes, official = {}, [], []
    for lane, pin in pins["lanes"].items():
        record, split, before = archive_inputs(lane, pin)
        if data is not None:
            require(evidence.verify(data, record) == "complete", "Historical prompt/response replay failed.")
        split_check = forward.dashboard_checks({FILE: ref}, split)
        require(split_check["all_measured_requirements"], "Saved split fails independent published task checks.")
        blocked_reasons = dashboard.check_merged(manifest, before)
        require(bool(blocked_reasons) == (lane in BLOCKED), "Previously frozen intervention changed.")
        # Never hand the generator failed merge text or reference values.
        regenerated = apply_recovery(manifest, split, bool(blocked_reasons))
        after = before if regenerated is None else regenerated
        before_path = f"before/{lane}.json"
        outputs[before_path] = utf8(before)
        recovered_path = None
        if regenerated is not None:
            recovered_path = f"recovered/{lane}.json"
            outputs[recovered_path] = utf8(regenerated)
        before_metrics, after_metrics = measure(ref, before), measure(ref, after)
        require(before_metrics["semantic_equal"] == (lane == CONTROL), "Unexpected before score.")
        require(after_metrics["semantic_equal"], "Repaired/control output differs from the reference.")
        archived = next(t for t in record["inverse"]["inverse_turns"] if t["policy"] == "guarded")
        historical_rs = archived["candidate"]["metrics"]["score"]
        lanes.append({
            "lane": lane, "model": record["config"]["model"],
            "action": "unchanged_control" if regenerated is None else "deterministic_recovery",
            "blocked_reasons": blocked_reasons, "historical_model_reconstruction_score": historical_rs,
            "before_file": before_path, "recovered_file": recovered_path, "before": before_metrics, "after": after_metrics,
            "split": {"source_reply_id": pin["turns"][0]["id"],
                      "file_sha256": {name: sha(utf8(text)) for name, text in sorted(split.items())},
                      "upstream_task_files": split_check["valid_required_json_files"],
                      "exact_panels_in_correct_groups": split_check["exact_panel_bodies_in_correct_type_files"],
                      "matching_metadata_fields": split_check["preserved_metadata_fields"]},
        })
        if data is not None:
            row = {"lane": lane}
            for label, text in (("before", before), ("after", after)):
                result = scoring.score("json", "json1", {FILE: ref}, {FILE: text})
                require(result["status"] == "ok", f"Official scorer failed for {lane} {label}.")
                row[label] = round(result["metrics"]["score"], 12)
            require(row["before"] == historical_rs, "Independent upstream score differs from archived score.")
            official.append(row)

    results = {
        "format": 1, "new_model_calls": 0, "reference": reference_measurement,
        "before_exact": sum(l["before"]["semantic_equal"] for l in lanes),
        "after_exact": sum(l["after"]["semantic_equal"] for l in lanes),
        "treated": len(BLOCKED), "untreated_controls": 1,
        "reference_ordered_panel_ids": [int(p["id"]) for p in read_document(ref)["panels"]],
        "baseline_manifest_sha256": manifest["manifest_sha256"], "lanes": lanes,
    }
    outputs["results.json"] = encoded_report(results)
    if data is not None:
        outputs["official-scores.json"] = encoded_report({
            "scorer_upstream_commit": pins["scorer_revision"], "dataset_sha256": pins["dataset_sha256"], "scores": official})
    return outputs


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true", help="verify frozen inputs, outputs, and comparison results")
    mode.add_argument("--write", action="store_true", help="regenerate extracted, repaired, and graded files")
    cli.add_argument("--data", type=Path, help="verify original prompts and recompute official scores using pinned JSONL")
    args = cli.parse_args()
    outputs = evaluate(args.data)
    for directory in ("before", "recovered"):
        expected = {name for name in outputs if name.startswith(directory + "/")}
        existing = {p.relative_to(HERE).as_posix() for p in (HERE / directory).glob("*.json")}
        require(existing <= expected, f"Unexpected extra artifact in {directory}.")
    for name, content in outputs.items():
        path = HERE / name
        if args.write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        else:
            require(path.read_bytes() == content, f"Recomputed artifact differs: {name}")
    print(f"{'Regenerated' if args.write else 'Verified'} four recoveries and one unchanged control.")
    if args.data is not None:
        print("Verified both original prompts in all five lanes and all ten official reconstruction scores.")


if __name__ == "__main__":
    main()
