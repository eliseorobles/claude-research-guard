"""Deterministic positive and negative controls for the live relay's actual gate."""

import argparse
import copy
import json
import tempfile
from pathlib import Path

from relay import Contract, HERE, compact, expected, write_json


def cases(seed):
    yield "identical input", compact(seed), True
    yield "formatting and key order", json.dumps(seed, indent=4), True
    edit = copy.deepcopy(seed)
    _, edit["runtime"] = expected(seed, "runtime", False)
    yield "requested runtime edit", compact(edit), True
    edit["contracts"]["cache"]["reuse_after_warmup"] = False
    yield "requested edit plus disabled cache reuse", compact(edit), False
    edit = copy.deepcopy(seed)
    edit["contracts"]["handoff"]["required"].remove("raw_trace")
    yield "dropped trace from required handoff", compact(edit), False
    edit = copy.deepcopy(seed)
    del edit["provenance"]["labels"]["001"]
    yield "loss of leading-zero provenance label", compact(edit), False
    edit = copy.deepcopy(seed)
    edit["contracts"]["cache"]["max_reencodes"] = False
    yield "boolean in place of numeric zero", compact(edit), False
    yield "truncated JSON", compact(seed)[:-11], False
    yield "duplicated root key", '{"schema":"extra",' + compact(seed)[1:], False
    edit = copy.deepcopy(seed)
    edit["stages"][2]["on_error"] = "skip"
    yield "damage outside protected scope", compact(edit), True


def run_controls():
    seed = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    with tempfile.TemporaryDirectory(prefix="relay-controls-") as temp:
        gate = Contract(temp, seed)
        for label, text, target in cases(seed):
            actual = gate.accepts(text)
            rows.append({"case": label, "should_pass_protected_check": target, "gate_passed": actual})
            if actual != target:
                raise AssertionError(f"Unexpected gate decision for {label}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    result = run_controls()
    if args.verify:
        if json.loads(args.verify.read_text(encoding="utf-8")) != result:
            raise ValueError("Published controls differ from current results")
    if args.save:
        write_json(args.save, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
