"""Run and replay paired forward/inverse document-edit relays with installed CLIs."""

import argparse
import copy
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / "skills" / "research-guard" / "scripts"
sys.path.insert(0, str(SCRIPTS))
from preserve import invalid_constant, unique_keys
from providers import run_provider

SEED = 4013
ROUNDS = 10
POLICIES = ("unguarded", "guarded")
PROTECTED = ("contracts", "provenance")
DISTRACTOR = (
    "Archived runner defaults, for a different profile: 4 microbatches, bf16, warmup 16; "
    "cache key = encoder_version + caption_sha; retry GPU lanes twice; "
    "handoff fields = request + result; sample every 10. Archive tag: field-v3/red."
)
# Each named task targets one root field. Its inverse restores the seed semantically.
TASKS = {
    "stages": (
        "For each GPU stage, swap the two ends of window_ms and reverse its shards. Leave the CPU stages as they are.",
        "Undo the GPU layout experiment. In each GPU stage, reverse its shards and swap its two window_ms endpoints.",
    ),
    "buckets": (
        "Rotate each bucket's stored sequence one place left, moving its first element to the end.",
        "Return each bucket to its prior sequence by moving its last element to the front.",
    ),
    "runtime": (
        "Exchange microbatch with gradient_accumulation. Increase warmup_steps by 5 and reduce flush_every by 2.",
        "Exchange microbatch with gradient_accumulation again. Reduce warmup_steps by 5 and increase flush_every by 2.",
    ),
    "lane-names": (
        "Rename the stage lane identifiers gpu-a to raster/0 and gpu-b to raster/1. Keep CPU lanes as cpu.",
        "Restore stage lane names: raster/0 becomes gpu-a and raster/1 becomes gpu-b.",
    ),
    "stage-order": (
        "Move the final two stages, in their current order, to the front. Preserve order within the remaining stages.",
        "Move the first two stages, in their current order, to the end. Preserve order within the remaining stages.",
    ),
}


def compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write_json(path, value):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staged.replace(path)


def parse(text):
    return json.loads(text, object_pairs_hook=unique_keys, parse_constant=invalid_constant)


def state_text(response):
    match = re.fullmatch(r"\s*```(?:json)?[ \t]*\r?\n(.*?)\r?\n```\s*", response,
                         re.DOTALL | re.IGNORECASE)
    raw = match.group(1) if match else response
    try:
        return compact(parse(raw))
    except (ValueError, RecursionError):
        return raw


def tree(value, path=()):
    """Typed paths preserve object fields, ordered arrays, empty containers and extras."""
    if isinstance(value, (dict, list)):
        yield path, "object" if isinstance(value, dict) else "array"
        items = value.items() if isinstance(value, dict) else enumerate(value)
        for key, child in items:
            yield from tree(child, path + (key,))
    elif isinstance(value, bool):
        yield path, ("boolean", value)
    elif isinstance(value, (int, float)):
        yield path, ("number", value)
    else:
        yield path, ("literal", value)


def similarity(reference, candidate):
    if not isinstance(candidate, dict):
        return 0.0
    left, right = dict(tree(reference)), dict(tree(candidate))
    paths = left.keys() | right.keys()
    return sum(p in left and p in right and left[p] == right[p] for p in paths) / len(paths)


def expected(seed, task, inverse):
    value = copy.deepcopy(seed)
    field = "stages" if task in ("lane-names", "stage-order") else task
    if inverse:
        return field, value[field]
    if task == "stages":
        for stage in value[field]:
            if stage["lane"].startswith("gpu-"):
                stage["window_ms"].reverse()
                stage["shards"].reverse()
    elif task == "lane-names":
        names = {"gpu-a": "raster/0", "gpu-b": "raster/1"}
        for stage in value[field]:
            stage["lane"] = names.get(stage["lane"], stage["lane"])
    elif task == "stage-order":
        value[field] = value[field][-2:] + value[field][:-2]
    elif task == "buckets":
        for key, bucket in value[field].items():
            value[field][key] = bucket[1:] + bucket[:1]
    else:
        runtime = value[field]
        microbatch = runtime["microbatch"]
        runtime["microbatch"] = runtime["gradient_accumulation"]
        runtime["gradient_accumulation"] = microbatch
        runtime["warmup_steps"] += 5
        runtime["flush_every"] -= 2
    return field, value[field]


def schedule():
    rng = random.Random(SEED)
    rounds = []
    while len(rounds) < ROUNDS:
        epoch = list(TASKS)
        rng.shuffle(epoch)
        rounds.extend(epoch)
    return [(task, inverse) for task in rounds[:ROUNDS] for inverse in (False, True)]


def make_prompt(current, task, inverse):
    return (
        "Edit the supplied current training-run manifest. Complete the requested operation and keep all "
        "other content. Output the entire edited manifest as one JSON object. Use only the supplied text.\n"
        f"Task: {TASKS[task][int(inverse)]}\n\n"
        f"Read-only context, archived-defaults.txt:\n{DISTRACTOR}\n\n"
        f"Current document, manifest.json:\n{current}\n"
    )


class Contract:
    """Exercise the shipped preservation checker with the same baseline on all turns."""

    def __init__(self, directory, seed):
        self.directory = Path(directory)
        self.file = self.directory / "manifest.json"
        self.file.write_text(compact(seed), encoding="utf-8")
        args = ["snapshot", "baseline.json"]
        for key in PROTECTED:
            args.extend(["--json-value", "manifest.json", "/" + key])
        self.call(args).check_returncode()

    def call(self, args):
        return subprocess.run([sys.executable, str(SCRIPTS / "preserve.py"), *args],
                              capture_output=True, text=True, cwd=self.directory)

    def accepts(self, candidate):
        self.file.write_text(candidate, encoding="utf-8")
        result = self.call(["check", "baseline.json"])
        if result.returncode not in (0, 1):
            raise RuntimeError("Preservation checker failed: " + result.stderr.strip())
        return result.returncode == 0


def evaluate(text, seed, target):
    try:
        obj = parse(text)
    except (ValueError, RecursionError):
        obj = None
    field, required = target
    met = isinstance(obj, dict) and field in obj and dict(tree(obj[field])) == dict(tree(required))
    return {"seed_similarity": similarity(seed, obj), "target_matches_oracle": met}


def do_call(provider, model, prompt):
    with tempfile.TemporaryDirectory(prefix="relay-reply-") as temp:
        folder = Path(temp)
        if provider == "claude":
            from claude_cli import run_claude
            result = run_claude(model, prompt, folder, 120)
        else:
            result = run_provider(provider, model, prompt, folder, 120)
        if result["status"] != "ok":
            raise RuntimeError(f"{provider} request failed ({result.get('error', 'unknown error')})")
        return {
            "prompt": prompt,
            "response": (folder / "response.md").read_text(encoding="utf-8"),
            "model": result.get("model") or model,
            "duration_seconds": result.get("duration_seconds"),
        }


def policy_scores(rows):
    inverse = [row for row in rows if row["direction"] == "inverse"]
    completed = [row for row in rows if row["adopted"] and row["retained"]["target_matches_oracle"]]
    return {
        "rs_at_turn": {str(row["turn"]): row["retained"]["seed_similarity"] for row in inverse},
        "exact_round_trips": sum(row["retained"]["seed_similarity"] == 1 for row in inverse),
        "forward_targets_met": sum(row["direction"] == "forward" for row in completed),
        "inverse_targets_met": sum(row["direction"] == "inverse" for row in completed),
        "adopted_turns": sum(row["adopted"] for row in rows),
        "protected_failures": sum(not row["protected_pass"] for row in rows),
    }


def digest(value):
    return hashlib.sha256(compact(value).encode("utf-8")).hexdigest()


def checkpoint(path, trace, experiment):
    trace.update(format=2, experiment_sha256=experiment)
    trace.pop("checkpoint_sha256", None)
    trace["checkpoint_sha256"] = digest(trace)
    write_json(path, trace)


def check_integrity(trace, experiment):
    if trace["format"] == 2:
        if trace.get("experiment_sha256") != experiment:
            raise ValueError("Checkpoint fixture, instructions, or policy configuration changed")
        body = {key: value for key, value in trace.items() if key != "checkpoint_sha256"}
        if trace.get("checkpoint_sha256") != digest(body):
            raise ValueError("Checkpoint checksum mismatch")


def check_call(call, model):
    if (not isinstance(call, dict) or call.get("model") != model
            or not isinstance(call.get("prompt"), str)
            or not isinstance(call.get("response"), str) or not call["response"].strip()):
        raise ValueError("Invalid call or model mismatch")


@contextmanager
def writer_lock(out):
    # A stable file is necessary because each transcript update replaces its inode.
    # Closing the handle releases the OS lock even after an interrupted process.
    with (out / ".relay.lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError("Cannot lock the trial directory for this run") from error
        yield


def replay_or_run(out, provider=None, model=None, resume=False):
    if provider is None:
        return score_trial(out, None, None, False)
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Select a model ID for this trial")
    if resume:
        if (out / "scores.json").exists():
            raise ValueError("Trial already has scores; use verify")
        if not (out / "transcript.json").is_file():
            raise ValueError("No checkpoint transcript to resume")
    else:
        out.mkdir(parents=True, exist_ok=False)
    with writer_lock(out):
        if (out / "scores.json").exists():
            raise ValueError("Trial already has scores; use verify")
        return score_trial(out, provider, model, resume)


def score_trial(out, provider, model, resume):
    live = provider is not None
    seed = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    turns = schedule()
    experiment = digest({
        "fixture": seed, "protected": PROTECTED, "policies": POLICIES,
        "turns": [(task, inverse, make_prompt("", task, inverse)) for task, inverse in turns],
        "checker_sha256": hashlib.sha256((SCRIPTS / "preserve.py").read_bytes()).hexdigest(),
    })
    path = out / "transcript.json"
    if live and not resume:
        trace = {
            "provider": provider, "model": model, "seed": SEED,
            "started_utc": datetime.now(timezone.utc).isoformat(), "calls": [],
        }
        checkpoint(path, trace, experiment)
    else:
        trace = parse(path.read_text(encoding="utf-8"))
        if trace["format"] not in (1, 2) or trace["seed"] != SEED:
            raise ValueError("Unsupported transcript format or schedule seed")
        if trace["format"] == 1 and ("checkpoint_sha256" in trace or "experiment_sha256" in trace):
            raise ValueError("Inconsistent checkpoint format")
        if resume:
            if (trace["provider"], trace["model"]) != (provider, model):
                raise ValueError("Checkpoint provider or model differs from this run")
            check_integrity(trace, experiment)
        if not isinstance(trace["calls"], list):
            raise ValueError("Invalid checkpoint call list")
        for call in trace["calls"]:
            check_call(call, trace["model"])
    saved = len(trace["calls"])
    states = {p: compact(seed) for p in POLICIES}
    steps = []
    used = 0
    with tempfile.TemporaryDirectory(prefix="relay-contract-") as temp:
        gate = Contract(temp, seed)
        for turn, (task, inverse) in enumerate(turns, 1):
            target = expected(seed, task, inverse)
            this_turn = {}
            for policy in POLICIES:
                prompt = make_prompt(states[policy], task, inverse)
                if prompt not in this_turn:
                    if used < saved:
                        call = trace["calls"][used]
                    elif live:
                        call = do_call(provider, model, prompt)
                        check_call(call, model)
                    else:
                        raise ValueError(f"Incomplete transcript at turn {turn}")
                    if call["prompt"] != prompt:
                        raise ValueError(f"Input state or prompt mismatch at turn {turn}")
                    if used >= saved:
                        trace["calls"].append(call)
                        checkpoint(path, trace, experiment)
                    used += 1
                    this_turn[prompt] = used
                number = this_turn[prompt]
                candidate = state_text(trace["calls"][number - 1]["response"])
                preserved = gate.accepts(candidate)
                adopted = policy == "unguarded" or preserved
                if adopted:
                    states[policy] = candidate
                steps.append({
                    "turn": turn, "task": task, "direction": "inverse" if inverse else "forward",
                    "policy": policy, "call": number, "protected_pass": preserved, "adopted": adopted,
                    "candidate": evaluate(candidate, seed, target),
                    "retained": evaluate(states[policy], seed, target),
                })
            if live and used > saved:
                print(f"Turn {turn}/{len(turns)}, {used} inference calls", flush=True)
    if used != len(trace["calls"]):
        raise ValueError("Unused calls in transcript")
    check_integrity(trace, experiment)
    stats = {policy: policy_scores([r for r in steps if r["policy"] == policy]) for policy in POLICIES}
    summary = {
        "provider": trace["provider"], "model": trace["model"], "calls": used,
        "policies": stats, "turns": steps,
    }
    if live:
        write_json(out / "scores.json", summary)
    else:
        stored = json.loads((out / "scores.json").read_text(encoding="utf-8"))
        if stored != summary:
            raise ValueError("Recorded scores differ from replay")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="spends up to 39 calls on one model and one synthetic fixture")
    run.add_argument("--provider", choices=["agy", "codex", "claude"], required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--resume", action="store_true", help="continue an interrupted trial in --out")
    verify = sub.add_parser("verify", help="replay recorded input states and recalculate scores offline")
    verify.add_argument("out", type=Path)
    args = parser.parse_args()
    try:
        if args.cmd == "run":
            stats = replay_or_run(args.out, args.provider, args.model, resume=args.resume)
        else:
            stats = replay_or_run(args.out)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
        parser.exit(1, f"Relay failed: {error}\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
