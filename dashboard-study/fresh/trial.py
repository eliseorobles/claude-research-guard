"""Run or replay a two-turn, paired dashboard editing trial."""

import argparse
import hashlib
import json
import re
import sys
import tempfile
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "released-study"))
from relay import inspect_candidate
sys.path.insert(0, str(ROOT / "skills/research-guard/scripts"))
from preserve import canonical, invalid_constant, unique_keys
sys.path.insert(0, str(ROOT / "benchmark"))
import opencode_cli


CASES = ("greenhouse", "kiln", "ferry")
MODELS = {"kimi": "opencode-go/kimi-k3.1-pro", "qwen": "opencode-go/qwen4-max"}
POLICIES = ("earlier", "dashboard")
MERGED = "dashboard.json"
LEGACY_NAME = "grafana_k8s_api_server.json"
SEED = 4028
LIMIT = 3

SPLIT = """Split dashboard.json by panel type. Put the top-level dashboard metadata in base.json and the complete panels in one <type>_panels.json file per present type. Each group file is an array of panel objects. Keep every top-level setting and each panel's complete content, including extension options. Omit panels from base.json or use an empty panels array there. Group order is immaterial. You may include a split-only panel_order array in base.json listing the original IDs in their original sequence."""
MERGE = """Merge these files into one dashboard.json. Restore every dashboard setting and panel. Reconstruct the global panel order from base.json's panel_order if provided, otherwise sort panels by ascending gridPos.y then gridPos.x, which uniquely identifies their original positions in these dashboards. Remove the split-only panel_order and replace any empty base panels array with the restored panels."""
FORMAT = """Use only the supplied current files. Return one JSON object mapping each output filename to its JSON document as a value. There should be no other files. Do not call tools."""


def parse(text):
    return json.loads(text, object_pairs_hook=unique_keys, parse_constant=invalid_constant)


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def same(left, right):
    def typed(value):
        return canonical(json.loads(encode(value), parse_int=Decimal, parse_float=Decimal))
    return typed(left) == typed(right)


def unpack(answer):
    text = answer.strip()
    try:
        value = parse(text)
    except (ValueError, RecursionError):
        if len(re.findall(r"(?m)^```", text)) != 2:
            return {}
        fence = re.search(r"^```(?:json)?[ \t]*\r?\n(.*?)\r?\n```[ \t]*\r?$", text,
                          re.DOTALL | re.MULTILINE | re.IGNORECASE)
        if fence is None:
            return {}
        outside = text[:fence.start()] + "\n" + text[fence.end():]
        for brace in re.finditer(r"\{", outside):
            try:
                json.JSONDecoder().raw_decode(outside[brace.start():])
                return {}
            except (ValueError, RecursionError):
                pass
        try:
            value = parse(fence.group(1))
        except (ValueError, RecursionError):
            return {}
    try:
        encode(value)  # Exclude numeric overflow before constructing the next request.
    except (ValueError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


def make_prompt(direction, current):
    return (SPLIT if direction == "split" else MERGE) + "\n" + FORMAT + "\n\nCurrent files:\n" + encode(current)


def split_targets(seed):
    return ["base.json"] + sorted({p["type"] + "_panels.json" for p in seed["panels"]})


def exact_split(seed, files):
    if set(files) != set(split_targets(seed)) or not isinstance(files["base.json"], dict):
        return False
    base = files["base.json"].copy()
    if "panels" in base and base.pop("panels") != []:
        return False
    order = [p["id"] for p in seed["panels"]]
    if "panel_order" in base and not same(base.pop("panel_order"), order):
        return False
    metadata = {k: v for k, v in seed.items() if k != "panels"}
    if not same(base, metadata):
        return False
    for name in split_targets(seed)[1:]:
        kind = name[:-len("_panels.json")]
        panels = files[name]
        if not isinstance(panels, list) or not all(isinstance(p, dict) and "id" in p for p in panels):
            return False
        # A sorted multiset checks contents, duplicates and group membership while ignoring group order.
        key = lambda p: encode(p["id"])
        expected = sorted((p for p in seed["panels"] if p["type"] == kind), key=key)
        if not same(sorted(panels, key=key), expected):
            return False
    return True


def gate(policy, direction, seed, baseline, current, files):
    from dashboard import check_merged, check_split
    blobs = {k: encode(v) for k, v in files.items()}
    if policy == "dashboard":
        if direction == "split":
            return check_split(baseline, blobs)
        if set(blobs) != {MERGED}:
            return ["files_changed"]
        return check_merged(baseline, blobs[MERGED])
    def old_names(values):
        return {LEGACY_NAME if k == MERGED else k: encode(v) for k, v in values.items()}
    states = ("basic_state", "panel_type_split") if direction == "split" else ("panel_type_split", "basic_state")
    targets = split_targets(seed) if direction == "split" else [LEGACY_NAME]
    edit = (*states, "", targets, direction)
    return inspect_candidate("json1", edit, old_names(current), old_names(files), {})["reasons"]


def evaluate(seed, ask):
    from dashboard import make_baseline
    baseline = make_baseline(encode(seed))
    initial = {MERGED: seed}
    split_call = ask("split", make_prompt("split", initial))
    split = unpack(split_call["response"]) if split_call["status"] == "ok" else {}
    split_exact = exact_split(seed, split) if split_call["status"] == "ok" else None
    inverse_call = None
    arms = {}
    for policy in POLICIES:
        row = {"split_call": split_call["id"], "split_exact": split_exact, "merge_call": None,
               "split_adopted": None, "merge_adopted": None, "merge_exact": None,
               "completed_round_trip": False}
        arms[policy] = row
        if split_call["status"] != "ok":
            row["status"] = "split_request_failed"
            continue
        reasons = gate(policy, "split", seed, baseline, initial, split)
        row.update(split_reasons=reasons, split_adopted=not reasons)
        if reasons:
            row["status"] = "split_held_inverse_skipped"
            continue
        if inverse_call is None:
            inverse_call = ask("merge", make_prompt("merge", split))
        row["merge_call"] = inverse_call["id"]
        if inverse_call["status"] != "ok":
            row["status"] = "merge_request_failed"
            continue
        merged = unpack(inverse_call["response"])
        correct = set(merged) == {MERGED} and same(merged[MERGED], seed)
        reasons = gate(policy, "merge", seed, baseline, split, merged)
        row.update(merge_reasons=reasons, merge_adopted=not reasons, merge_exact=correct,
                   completed_round_trip=split_exact and correct and not reasons,
                   status="merge_held" if reasons else "merge_adopted")
    return arms


def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def trial(case, editor, folder, live):
    fixture = (HERE / "fixtures" / (case + ".json")).read_bytes().decode()
    seed = parse(fixture)
    config = {"case": case, "model": MODELS[editor], "seed": SEED, "fixture_sha256": digest(fixture),
              "max_attempts": LIMIT, "provider": "OpenCode Go API", "policies": list(POLICIES)}
    output = folder / "trial.json"
    if live:
        folder.mkdir(parents=True, exist_ok=False)
        record = {"config": config, "calls": [], "status": "running"}
        write(output, record)
    else:
        record = parse(output.read_text(encoding="utf-8"))
        if record["config"] != config:
            raise ValueError("Model, protocol or fixture differs from the recorded trial")
    count = 0

    def ask(direction, prompt):
        nonlocal count
        count += 1
        if count > LIMIT:
            raise ValueError("Case attempt cap reached")
        if not live:
            if count > len(record["calls"]):
                raise ValueError("Missing call")
            call = record["calls"][count - 1]
        else:
            call = {"id": count, "direction": direction, "prompt": prompt, "prompt_sha256": digest(prompt),
                    "started_utc": datetime.now(timezone.utc).isoformat(), "status": "started"}
            record["calls"].append(call)
            write(output, record)
            with tempfile.TemporaryDirectory(prefix="fresh-dashboard-") as private:
                scratch = Path(private)
                result = opencode_cli.run_opencode(MODELS[editor], prompt, scratch, 300)
                call.update({k: result[k] for k in ("status", "error", "duration_seconds", "billing_source",
                                                    "balance_cost_usd", "reported_model") if k in result})
                if call["status"] == "ok":
                    call["response"] = (scratch / "response.md").read_bytes().decode()
                    call["response_sha256"] = digest(call["response"])
            write(output, record)
        if (call["id"], call["direction"], call["prompt"], call["prompt_sha256"]) != (count, direction, prompt, digest(prompt)):
            raise ValueError("Call or prompt differs from the reconstructed state")
        if call["status"] == "ok":
            model = config["model"]
            identities = (model.split("/", 1)[1], model, opencode_cli.MODELS[model])
            if (call.get("reported_model") not in identities or
                    call["response_sha256"] != digest(call["response"]) or
                    type(call["balance_cost_usd"]) not in (int, float) or call["balance_cost_usd"] != 0
                    or call["billing_source"] not in ("go", "go-plus", "go-teams")):
                raise ValueError("Invalid answer digest, model identity or subscription receipt")
        elif call["status"] != "error":
            raise ValueError("Unfinished provider call")
        return call

    arms = evaluate(seed, ask)
    if count != len(record["calls"]):
        raise ValueError("Unexpected additional calls")
    status = "provider_error" if any(c["status"] == "error" for c in record["calls"]) else "complete"
    if live:
        record.update(arms=arms, status=status)
        write(output, record)
    elif record["arms"] != arms or record["status"] != status:
        raise ValueError("Saved outcomes differ from offline replay")
    return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["run", "verify"])
    cli.add_argument("editor", choices=MODELS)
    cli.add_argument("case", choices=CASES)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    record = trial(args.case, args.editor, args.folder, args.action == "run")
    print(json.dumps({"status": record["status"], "attempts": len(record["calls"]), "arms": record["arms"]}))
    sys.exit(int(record["status"] != "complete"))
