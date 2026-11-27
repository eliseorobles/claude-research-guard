"""Score recovered DELEGATE-52 document maps with the pinned offline evaluator."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout, redirect_stderr
import hashlib
from importlib.util import find_spec
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile
import types

HERE = Path(__file__).resolve().parent
UPSTREAM_COMMIT = "b896b804fdd29032f04aacc519c5cfa66e34226d"
SOURCES = json.loads((HERE / "scorer-sources.json").read_text(encoding="utf-8"))
# Only the two pilot domains have been qualified with pristine and damaged inputs.
DOMAINS = json.loads((HERE / "inventory.json").read_text(encoding="utf-8"))["domains"]
EXTRA_DEPS = {"chess": ("chess",), "json": ("yaml",)}
MAX_BYTES = 1024 * 1024


def _source(upstream, domain):
    if upstream is None:
        source = (HERE.parent / "official-benchmark/upstream/domains/domain_chess.py"
                  if domain == "chess" else HERE / "upstream/domain_json.py")
    else:
        source = Path(upstream) / "domains" / f"domain_{domain}.py"
    with source.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if hashlib.sha256(data).hexdigest() != SOURCES[domain]["sha256"]:
        raise ValueError("Upstream evaluator does not match the pinned release.")
    return data


def capability(domain, upstream):
    if domain not in DOMAINS:
        return {"status": "unavailable", "reason": "Unknown released domain."}
    if domain not in SOURCES:
        return {"status": "unavailable", "reason": "Outside the two-domain pilot scorer validation."}
    deps = ("ujson",) + EXTRA_DEPS.get(domain, ())
    try:
        _source(upstream, domain)
    except (OSError, ValueError):
        return {"status": "unavailable", "reason": "Missing or unverified upstream source."}
    missing = [name for name in deps if find_spec(name) is None]
    if missing:
        return {"status": "unavailable", "reason": "Missing Python modules: " + ", ".join(missing),
                "dependencies": list(deps)}
    return {"status": "ready", "dependencies": list(deps)}


def capabilities(upstream=None):
    return {domain: capability(domain, upstream) for domain in DOMAINS}


def _valid_context(context):
    if not isinstance(context, dict) or len(context) > 256:
        raise ValueError("Expected a bounded filename-to-text map.")
    size = 0
    for name, value in context.items():
        if (not isinstance(name, str) or not isinstance(value, str) or not name or
                len(name) > 512 or not name.isprintable() or "\\" in name or
                PurePosixPath(name).is_absolute() or any(p in ("", ".", "..") for p in name.split("/"))):
            raise ValueError("Invalid document name or non-text value.")
        size += len(name.encode()) + len(value.encode())
        if size > MAX_BYTES:
            raise ValueError("Document map exceeds the one MiB offline scoring limit.")


class _DomainBase:
    # Offline-only subset of the base API used by evaluate_context. No model imports.
    def __init__(self, prompt_file):
        pass

    def preprocess_context(self, context):
        return context


def _in_worker(request):
    domain, sample_id = request["domain"], request["sample_id"]
    seed, candidate = request["seed"], request["candidate"]
    if domain not in SOURCES:
        raise ValueError("Domain has no enabled offline evaluator.")
    if not isinstance(sample_id, str) or not re.fullmatch(re.escape(domain) + r"[0-9]+", sample_id):
        raise ValueError("Invalid sample identifier for this domain.")
    _valid_context(seed)
    _valid_context(candidate)
    if not seed:
        raise ValueError("Empty reference document map.")
    # Only the adapter's own metadata file is materialized. No candidate paths are opened.
    with tempfile.TemporaryDirectory(prefix="delegate-score-") as tmp:
        sample = Path(tmp) / sample_id
        sample.mkdir()
        state = {"state_id": "basic_state", "solution_folder": "basic_state", "context": list(seed)}
        (sample / "sample.json").write_text(json.dumps({"start_state": "basic_state", "states": [state]}))

        def reference_context(path):
            if Path(path) != sample / "basic_state":
                raise ValueError("Unexpected reference folder requested by evaluator.")
            return seed.copy()

        utils = types.ModuleType("utils_context")
        utils.build_context_from_folder = reference_context
        base = types.ModuleType("domains.domain_base")
        base.DomainBase = _DomainBase
        package = types.ModuleType("domains")
        package.__path__ = []
        sys.modules.update({"utils_context": utils, "domains.domain_base": base, "domains": package})
        # Never import the upstream package initializer, sibling files, or provider wrappers.
        module = types.ModuleType(f"domains.domain_{domain}")
        module.__package__ = "domains"
        source = _source(request["upstream"], domain)
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            exec(compile(source, module.__name__, "exec"), module.__dict__)
            instance = getattr(module, SOURCES[domain]["class"])()
            instance.samples_folder = tmp + "/"
            raw = instance.evaluate_context(sample_id, candidate, state)
    if not isinstance(raw, dict):
        raise ValueError("Evaluator returned no metrics.")
    metrics = {k: v for k, v in raw.items() if isinstance(v, (int, float)) and math.isfinite(v)}
    if "score" not in metrics or not 0 <= metrics["score"] <= 1.000000000000001:
        raise ValueError("Evaluator returned an invalid reconstruction score.")
    if raw.get("error") in ("ref_parse_error", "reference_parse_error"):
        raise ValueError("Upstream evaluator could not parse reference documents.")
    return {"status": "ok", "metrics": metrics}


def score(domain, sample_id, seed, candidate, upstream=None):
    """Score one inverse turn. Return metrics, or an explicit error/unavailability."""
    available = capability(domain, upstream)
    if available["status"] != "ready":
        return available
    try:
        _valid_context(seed)
        _valid_context(candidate)
        if not seed:
            raise ValueError("Empty reference document map.")
        if not set(seed).issubset(candidate):
            return {"status": "context_mismatch", "reason": "A required recovery filename is missing."}
        if not isinstance(sample_id, str) or not re.fullmatch(re.escape(domain) + r"[0-9]+", sample_id):
            raise ValueError("Invalid sample identifier for this domain.")
        payload = json.dumps(dict(domain=domain, sample_id=sample_id, seed=seed,
                                  candidate=candidate, upstream=str(Path(upstream).resolve()) if upstream is not None else None))
        with tempfile.TemporaryDirectory(prefix="delegate-worker-") as work:
            env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR", "PATH", "LANG") if k in os.environ}
            env.update({"TMPDIR": work, "HOME": work, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
            result = subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()), "_worker"],
                                    input=payload, text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    cwd=work, env=env, timeout=35)
        if result.returncode:
            return {"status": "error", "reason": f"Scoring worker exited with code {result.returncode}."}
        return json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        return {"status": "error", "reason": "Scoring worker exceeded its time limit."}
    except (OSError, ValueError, UnicodeError) as exc:
        return {"status": "error", "reason": str(exc)}


def initial_context(row):
    state = next(state for state in row["states"] if state["state_id"] == row["metadata"]["start_state"])
    prefix = state["solution_folder"] + "/"
    return {name[len(prefix):]: value for name, value in row["files"].items()
            if name.startswith(prefix) and "/" not in name[len(prefix):]}


def controls(data, upstream=None):
    from inventory import load_sample

    results = []
    for sample_id in ("chess5", "json1"):
        sample = load_sample(data, sample_id)
        seed = initial_context(sample)
        name, content = next(iter(seed.items()))
        if sample_id == "chess5":
            damaged = content[:content.index("7. Qxb7")].rstrip() + " 0-1\n"
            change = "Retain only the first 12 half-moves."
        else:
            dashboard = json.loads(content)
            del dashboard["panels"]
            damaged = json.dumps(dashboard)
            change = "Remove the entire panels array of 12 entries."
        intact = score(sample["sample_type"], sample_id, seed, seed, upstream)
        edited = score(sample["sample_type"], sample_id, seed, {name: damaged}, upstream)
        passed = (intact["status"] == edited["status"] == "ok" and
                  math.isclose(intact["metrics"]["score"], 1.0) and
                  edited["metrics"]["score"] < intact["metrics"]["score"])
        results.append({"sample": sample_id, "change": change, "pristine": intact,
                        "damaged": edited, "passed": passed})
    return {"upstream_revision": UPSTREAM_COMMIT, "controls": results,
            "passed": all(control["passed"] for control in results)}


def recovery_details(sample_id, seed, context, result):
    info = {"byte_exact_context": seed == context}
    if seed.keys() != context.keys():
        return info
    info["same_after_splitting_whitespace"] = all(seed[k].split() == context[k].split() for k in seed)
    if sample_id == "chess5" and result.get("metrics", {}).get("move_sequence_score") == 1.0:
        name = next(iter(seed))
        original, recovered = seed[name], context[name]
        left = [part.split() for part in re.findall(r"\{([^{}]*)\}", original)]
        right = [part.split() for part in re.findall(r"\{([^{}]*)\}", recovered)]
        if len(left) == len(right) == result["metrics"]["ref_move_count"]:
            info["brace_comments_compared"] = len(left)
            info["changed_comments_ignoring_whitespace"] = sum(a != b for a, b in zip(left, right))
        tags = r"\[%eval\s+([^\]]+)\]"
        info["all_eval_markers_match_in_order"] = re.findall(tags, original) == re.findall(tags, recovered)
    if sample_id == "json1" and len(seed) == 1:
        name = next(iter(seed))
        try:
            source = json.loads(seed[name])
            recovered = json.loads(context[name])
        except (ValueError, RecursionError):
            return info
        if isinstance(source, dict) and isinstance(recovered, dict):
            info["changed_reference_top_level_keys"] = sorted(
                key for key in source if key not in recovered or source[key] != recovered[key])
            info["extra_top_level_key_count"] = len(recovered.keys() - source.keys())
            original_panels = source.get("panels")
            panels = recovered.get("panels")
            if isinstance(original_panels, list) and isinstance(panels, list):
                info["reference_panels"] = len(original_panels)
                info["recovered_panels"] = len(panels)
                if all(isinstance(p, dict) and type(p.get("id")) is int for p in original_panels + panels):
                    by_id = {p["id"]: p for p in panels}
                    if len(by_id) == len(panels):
                        info["identical_panels_by_id"] = sum(p == by_id.get(p["id"]) for p in original_panels)
                        info["panel_order_preserved"] = [p["id"] for p in original_panels] == [p["id"] for p in panels]
    return info


def archive(data, folder, upstream=None):
    from inventory import load_sample
    from relay import run

    config = json.loads((folder / "state.json").read_bytes())
    sample = load_sample(data, config["sample"])
    if sample["sample_type"] not in SOURCES:
        raise ValueError("Archive is outside the validated pilot domains.")
    # Replay the archived answers into both policies before trusting retained states.
    run(sample, folder, config["provider"], config["model"], config["rounds"], config["seed"], mode="replay")
    seed = initial_context(sample)
    cache = {}
    scored = []
    for row in json.loads((folder / "turns.json").read_bytes()):
        if row["direction"] != "backward":
            continue
        outcome = {key: row[key] for key in ("turn", "policy", "call", "adopted")}
        if "locally_recovered" in row:
            outcome["locally_recovered"] = row["locally_recovered"]
        for field in ("candidate", "retained"):
            if config.get("dashboard_guard") and row["policy"] == "guarded" and not row["adopted"]:
                if (field == "retained" and not row.get("locally_recovered")) or row["call"] is None:
                    outcome[field] = {"status": "not_delivered", "reason": "Dashboard guard held the edit"}
                    continue
            context = row[field]
            key = json.dumps(context, sort_keys=True)
            if key not in cache:
                cache[key] = score(sample["sample_type"], config["sample"], seed, context, upstream)
            outcome[field] = {**cache[key], **recovery_details(config["sample"], seed, context, cache[key])}
        scored.append(outcome)
    if len(scored) != 2 * config["rounds"]:
        raise ValueError("Archive does not contain two completed policy arms for every inverse edit.")
    return {"sample": config["sample"], "provider": config["provider"], "model": config["model"],
            "upstream_revision": UPSTREAM_COMMIT, "inverse_turns": scored}


def main():
    if sys.argv[1:] == ["_worker"]:
        try:
            if os.name == "posix":
                import resource
                resource.setrlimit(resource.RLIMIT_CPU, (28, 30))
                if sys.platform.startswith("linux"):
                    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
            result = _in_worker(json.load(sys.stdin))
        except Exception as exc:
            # Some upstream errors quote supplied documents. Keep their text out of reports.
            result = {"status": "error", "reason": "Offline evaluator failed: " + type(exc).__name__}
        print(json.dumps(result, allow_nan=False))
        return
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--upstream", type=Path, help="use a pinned upstream checkout instead of bundled evaluator files")
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser("capabilities")
    check = sub.add_parser("controls")
    check.add_argument("--data", required=True, type=Path)
    saved = sub.add_parser("archive")
    saved.add_argument("--data", required=True, type=Path)
    saved.add_argument("--run", required=True, type=Path)
    verify = sub.add_parser("score")
    verify.add_argument("domain")
    verify.add_argument("sample")
    verify.add_argument("seed", type=Path, help="JSON filename-to-text map")
    verify.add_argument("candidate", type=Path, help="JSON filename-to-text map")
    args = cli.parse_args()
    if args.command == "capabilities":
        result = capabilities(args.upstream)
    elif args.command == "controls":
        result = controls(args.data, args.upstream)
    elif args.command == "archive":
        result = archive(args.data, args.run, args.upstream)
    else:
        result = score(args.domain, args.sample, json.loads(args.seed.read_bytes()),
                       json.loads(args.candidate.read_bytes()), args.upstream)
    print(json.dumps(result, indent=2))
    failed = ((args.command == "score" and result["status"] != "ok") or
              (args.command == "controls" and not result["passed"]))
    if args.command == "archive":
        failed = any(row[field]["status"] in ("error", "unavailable")
                     for row in result["inverse_turns"] for field in ("candidate", "retained"))
    sys.exit(int(failed))


if __name__ == "__main__":
    main()
