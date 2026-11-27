"""Run a paired edit relay or replay its private checkpoint offline."""

import argparse
import collections
import contextlib
import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import tempfile

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE.parent / "official-benchmark" / "upstream"
sys.path.insert(0, str(UPSTREAM))
sys.path.append(str(HERE.parent / "skills/research-guard/scripts"))
import dashboard
from utils_context import (format_file_names_for_prompt, is_context_complete, is_wildcard,
                           matches_wildcard, parse_context_string, stringify_context)

POLICIES = ("unguarded", "guarded")
RECEIPT_FIELDS = ("billing_source", "balance_cost_usd", "reported_model")
SCHEMA = 1
LEGACY_DASHBOARD = "uid-only"
LOSSLESS_DASHBOARD = "split-merge-v2"
RECOVER_DASHBOARD = "split-merge-v3"
DASHBOARD_FILE = "grafana_k8s_api_server.json"
PGN_STATES = {"space_state", "imbalances_state", "purpose_state", "squares_state", "activity_state",
              "cpx_overlay_state"}
PGN_HEADER = re.compile(r'^\[(Event|Site|Date|Round|White|Black|Result)\s+"((?:\\.|[^"\\])*)"\s*\]\s*$',
                        re.MULTILINE)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def digest(value):
    encoded = value.encode("utf-8") if isinstance(value, str) else canonical(value).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_bytes())


def store(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as out:
        json.dump(value, out, ensure_ascii=True)
        out.flush()
        os.fsync(out.fileno())
        staged = out.name
    os.replace(staged, path)


def from_folder(sample, folder):
    # Upstream build_context_from_folder ignores subdirectories, including any
    # committed intermediate solutions. Only the current start state and fixed
    # distractor directories are loaded by this worker.
    prefix = folder + "/"
    return {name[len(prefix):]: text for name, text in sample["files"].items()
            if name.startswith(prefix) and "/" not in name[len(prefix):]}


def template():
    return (UPSTREAM / "prompts/domain_documents.txt").read_text(encoding="utf-8")


def schedule(sample, rounds, seed):
    start = sample["metadata"]["start_state"]
    states = {state["state_id"]: state for state in sample["states"]}
    edges = list(states[start]["prompts"])
    if not edges:
        raise ValueError("The starting state has no edits")
    rng = random.Random(digest([seed, sample["sample_id"], "edits"]))
    steps = []
    while len(steps) < 2 * rounds:
        epoch = edges.copy()
        rng.shuffle(epoch)
        for edge in epoch:
            dest = edge["target_state"]
            reverse = next(item for item in states[dest]["prompts"] if item["target_state"] == start)
            steps.extend([(start, dest, edge["prompt"], states[dest]["context"], "forward"),
                          (dest, start, reverse["prompt"], states[start]["context"], "backward")])
            if len(steps) == 2 * rounds:
                break
    return steps


def prompt_for(artifacts, distractors, edit, text_template, sample_id, seed, turn):
    context = {**artifacts, **distractors}
    keys = sorted(context)
    rng = random.Random(digest([seed, sample_id, turn, "context"]))
    rng.shuffle(keys)
    current = stringify_context({key: context[key] for key in keys})
    return (text_template.replace("[[INPUT_CONTEXT]]", current)
            .replace("[[FILE_NAMES]]", format_file_names_for_prompt(edit[3]))
            .replace("[[EDITING_OPERATION]]", edit[2]))


def invariant_checks(sample_id, edit, current, proposal):
    """Read only the pre-turn document and the candidate, never the initial seed."""
    source, target = edit[:2]
    if sample_id == "chess5" and {source, target} & PGN_STATES:
        name = "am112_vs_rashit49_queens_pawn.pgn"
        prior = collections.Counter(PGN_HEADER.findall(current.get(name, "")))
        if prior:
            return {"pgn_game_headers": prior == collections.Counter(PGN_HEADER.findall(proposal.get(name, "")))}
    if sample_id == "json1" and "panel_type_split" in (source, target):
        full = "grafana_k8s_api_server.json"
        before = "base.json" if source == "panel_type_split" else full
        after = "base.json" if target == "panel_type_split" else full
        try:
            prior = json.loads(current.get(before, ""))["uid"]
        except (ValueError, TypeError, KeyError):
            return {}
        if not isinstance(prior, str):
            return {}
        try:
            candidate = json.loads(proposal.get(after, ""))["uid"]
        except (ValueError, TypeError, KeyError):
            candidate = None
        return {"grafana_dashboard_uid": candidate == prior}
    return {}


def inspect_candidate(sample_id, edit, prior, candidate, distractors):
    targets = edit[3]
    missing = [pattern for pattern in targets if not is_context_complete(candidate, [pattern])]
    extras = [name for name in candidate if not any(
        matches_wildcard(name, pattern) if is_wildcard(pattern) else name == pattern for pattern in targets)]
    changed = [name for name in candidate if name in distractors and candidate[name] != distractors[name]]
    invariants = invariant_checks(sample_id, edit, prior, candidate)
    reasons = []
    if missing:
        reasons.append("missing_target")
    if extras:
        reasons.append("unexpected_output")
    if changed:
        reasons.append("changed_distractor")
    if not all(invariants.values()):
        reasons.append("invariant_failed")
    return {
        "reasons": reasons, "missing": sorted(missing), "unexpected": sorted(extras),
        "changed_distractors": sorted(changed), "invariants": invariants,
        # Upstream restricts extra output only for wildcard targets.
        "official_files_complete": not missing and (not any(map(is_wildcard, targets)) or not extras),
    }


def online_edit(provider, model, prompt, folder, timeout):
    from access import edit
    return edit(provider, model, prompt, folder, timeout)


def check_dashboard_transition(edit, prior, candidate, policy, baselines):
    if edit[1] == "panel_type_split":
        # Capture the most recently accepted full dashboard at the start of each
        # split/merge operation. The private baseline never enters the prompt.
        try:
            baselines[policy] = dashboard.make_baseline(
                prior[DASHBOARD_FILE], group_types=("stat", "timeseries", "table"))
        except (ValueError, KeyError):
            baselines.pop(policy, None)
    if policy not in baselines:
        return ["missing valid pre-split dashboard baseline"]
    if edit[1] == "panel_type_split":
        return dashboard.check_split(baselines[policy], candidate)
    return dashboard.check_merged(baselines[policy], candidate.get(DASHBOARD_FILE, ""))


class Requests:
    """Persist attempted and successful requests independently of scored turn rows."""

    def __init__(self, out, config, live, maximum, timeout, editor):
        self.out = out
        self.config = config
        self.live = live
        self.maximum = maximum
        self.timeout = timeout
        self.editor = editor
        self.consumed = set()
        self.cache = {}
        self.count = 0
        for path in sorted((out / "calls").glob("*.json")):
            call = read(path)
            self.count += 1
            if path.name != f"{self.count:03d}.json" or call["id"] != self.count:
                raise ValueError("Missing or misplaced archived request")
            if call["status"] != "ok":
                continue
            key = (call["turn"], call["prompt_hash"])
            if key in self.cache or digest(call["prompt"]) != key[1] or digest(call["response"]) != call["response_hash"]:
                raise ValueError("Duplicate or inconsistent request checkpoint")
            self.cache[key] = call

    def get(self, turn, prompt):
        signature = digest(prompt)
        key = (turn, signature)
        if key in self.cache:
            call = self.cache[key]
            if call["prompt"] != prompt:
                raise ValueError("Checkpoint prompt mismatch")
        else:
            if not self.live:
                raise ValueError(f"Incomplete archive at turn {turn}")
            if self.count >= self.maximum:
                raise RuntimeError("Per-case call limit reached (all recorded attempts count)")
            self.count += 1
            path = self.out / "calls" / f"{self.count:03d}.json"
            call = {"id": self.count, "turn": turn, "started_utc": now(), "prompt_hash": signature,
                    "prompt": prompt, "status": "started"}
            store(path, call)
            with tempfile.TemporaryDirectory(prefix="released-study-cli-") as temp:
                folder = Path(temp)
                result = self.editor(self.config["provider"], self.config["model"], prompt, folder, self.timeout)
                call.update(status="error", finished_utc=now(), duration_seconds=result.get("duration_seconds"))
                for field in RECEIPT_FIELDS:
                    if field in result:
                        call[field] = result[field]
                if result["status"] != "ok":
                    call["error"] = result.get("error", "provider failed")
                    store(path, call)
                    raise RuntimeError(call["error"])
                reply = (folder / "response.md").read_bytes().decode("utf-8")
                if not reply.strip():
                    call["error"] = "missing provider answer"
                    store(path, call)
                    raise RuntimeError(call["error"])
                call.update(status="ok", response=reply, response_hash=digest(reply))
                store(path, call)
            self.cache[key] = call
        self.consumed.add(call["id"])
        return call


@contextlib.contextmanager
def writer_lock(out):
    import fcntl
    with (out / ".writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another writer owns this checkpoint") from error
        yield


def summarize(rows, calls):
    result = {"distinct_successful_calls": len(calls.consumed), "request_attempts": calls.count, "policies": {}}
    for policy in POLICIES:
        subset = [row for row in rows if row["policy"] == policy]
        result["policies"][policy] = {
            "turns": len(subset), "adopted": sum(row["adopted"] for row in subset),
            "baseline_filename_contract_met": sum(row["checks"]["official_files_complete"] for row in subset),
            "invariant_evaluations": sum(len(row["checks"]["invariants"]) for row in subset),
            "distinct_changed_adoptions": sum(row["adopted"] and row["changed"] for row in subset),
            "forward_changed_adoptions": sum(row["direction"] == "forward" and row["adopted"] and row["changed"]
                                            for row in subset),
        }
        if any("locally_recovered" in row for row in subset):
            result["policies"][policy]["local_recoveries"] = sum(row.get("locally_recovered", False) for row in subset)
    return result


def public_results(config, rows, requests, metrics):
    """Copy only declared IDs, outcome categories, aggregate counts and one-way hashes."""
    summary = dict(config, metrics=metrics)
    summary["calls"] = [
        {"id": call["id"], "turn": call["turn"], "prompt_sha256": call["prompt_hash"],
         "response_sha256": call["response_hash"], "duration_seconds": call["duration_seconds"],
         **{key: call[key] for key in RECEIPT_FIELDS if key in call}}
        for call in sorted(requests.cache.values(), key=lambda c: c["id"])
    ]
    summary["turns"] = []
    for row in rows:
        checks = row["checks"]
        summary["turns"].append({
            "turn": row["turn"], "policy": row["policy"], "direction": row["direction"],
            "target_state": row["target_state"], "call": row["call"], "adopted": row["adopted"],
            "artifact_map_changed": row["changed"], "reasons": row["reasons"],
            "candidate_sha256": digest(row["candidate"]), "retained_sha256": digest(row["retained"]),
            "candidate_file_count": len(row["candidate"]), "retained_file_count": len(row["retained"]),
            "missing_target_count": len(checks["missing"]), "unexpected_output_count": len(checks["unexpected"]),
            "changed_distractor_count": len(checks["changed_distractors"]),
            "invariants": checks["invariants"], "official_files_complete": checks["official_files_complete"],
            **({"locally_recovered": row["locally_recovered"]} if "locally_recovered" in row else {}),
        })
    return summary


def run(sample, out, provider, model, rounds=10, seed=4013, maximum=39, timeout=180,
        mode="run", editor=online_edit, dashboard_guard=None):
    if not 1 <= rounds <= 10 or maximum < 0 or timeout < 1:
        raise ValueError("Use 1–10 rounds, a nonnegative call limit and positive timeout")
    live = mode != "replay"
    if mode == "run":
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        (out / "calls").mkdir(mode=0o700)
    domain, sample_id = sample["sample_type"], sample["sample_id"]
    start = sample["metadata"]["start_state"]
    initial_state = next(state for state in sample["states"] if state["state_id"] == start)
    initial = from_folder(sample, initial_state["solution_folder"])
    distractors = from_folder(sample, "distractor_context")
    if not initial or initial.keys() & distractors.keys():
        raise ValueError("Missing initial context or ambiguous distractor name")
    text_template = template()
    edits = schedule(sample, rounds, seed)
    if dashboard_guard is None:
        if mode == "run":
            dashboard_guard = RECOVER_DASHBOARD if sample_id == "json1" else LEGACY_DASHBOARD
        else:
            dashboard_guard = read(out / "state.json").get("dashboard_guard", LEGACY_DASHBOARD)
    if dashboard_guard not in (LEGACY_DASHBOARD, LOSSLESS_DASHBOARD, RECOVER_DASHBOARD):
        raise ValueError("Unknown dashboard guard version")
    config = {"version": SCHEMA, "sample": sample_id, "domain": domain, "start_state": start,
              "provider": provider, "model": model, "rounds": rounds, "seed": seed,
              "fixture_hash": digest(sample), "template_hash": digest(text_template),
              "schedule_hash": digest(edits)}
    if dashboard_guard != LEGACY_DASHBOARD and sample_id == "json1":
        config["dashboard_guard"] = dashboard_guard
    with writer_lock(out) if live else contextlib.nullcontext():
        if mode == "run":
            store(out / "state.json", config)
        elif read(out / "state.json") != config:
            raise ValueError("The checkpoint differs from the requested model, data or schedule")
        calls = Requests(out, config, live, min(maximum, 4 * rounds - 1), timeout, editor)
        rows = []
        current = {policy: initial for policy in POLICIES}
        dashboard_baselines = {}
        guarded_paused = False
        for turn, edit in enumerate(edits, 1):
            policies = list(POLICIES)
            random.Random(digest([seed, sample_id, turn, "arm"])).shuffle(policies)
            for policy in policies:
                prior = current[policy]
                paused = policy == "guarded" and guarded_paused
                call_id = None
                candidate = {}
                if not paused:
                    prompt = prompt_for(prior, distractors, edit, text_template, sample_id, seed, turn)
                    call = calls.get(turn, prompt)
                    call_id = call["id"]
                    candidate = parse_context_string(call["response"])
                checks = inspect_candidate(sample_id, edit, prior, candidate, distractors)
                if paused:
                    checks["reasons"] = ["awaiting_dashboard_correction"]
                    checks["invariants"] = {}
                elif config.get("dashboard_guard") and "panel_type_split" in edit[:2]:
                    problems = check_dashboard_transition(edit, prior, candidate, policy, dashboard_baselines)
                    checks["invariants"]["lossless_dashboard"] = not problems
                    checks["reasons"].extend(problems)
                    if policy == "guarded" and checks["reasons"]:
                        # The next edit assumes a successful transition. Wait for a
                        # correction instead of sending the held artifact as that state.
                        guarded_paused = True
                adopted = policy == "unguarded" or not checks["reasons"]
                retained = candidate if adopted else prior
                recovered = False
                if (not paused and not adopted and config.get("dashboard_guard") == RECOVER_DASHBOARD
                        and edit[0] == "panel_type_split" and policy in dashboard_baselines):
                    # The model's merge remains rejected. Only the last accepted
                    # split supplies values for the local replacement.
                    try:
                        repaired = dashboard.recover_merged(dashboard_baselines[policy], prior)
                    except ValueError as exc:
                        checks["reasons"].append(f"local_recovery_failed: {exc}")
                    else:
                        retained = {DASHBOARD_FILE: repaired}
                        recovered = True
                        guarded_paused = False
                current[policy] = retained
                rows.append({"turn": turn, "direction": edit[4], "policy": policy, "target_state": edit[1],
                             "call": call_id, "adopted": adopted, "changed": not paused and prior != candidate,
                             "checks": checks, "reasons": checks["reasons"], "candidate": candidate,
                             "retained": retained,
                             **({"locally_recovered": recovered} if config.get("dashboard_guard") == RECOVER_DASHBOARD else {})})
            if live:
                store(out / "turns.json", rows)
        if calls.consumed != {call["id"] for call in calls.cache.values()}:
            raise ValueError("Checkpoint has successful calls outside this trajectory")
        stats = summarize(rows, calls)
        public = public_results(config, rows, calls, stats)
        if live:
            store(out / "metrics.json", stats)
            store(out / "public.json", public)
        elif (read(out / "turns.json") != rows or read(out / "metrics.json") != stats
              or read(out / "public.json") != public):
            raise ValueError("Archived rows, metrics or export disagree with replay")
        return stats


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    live = sub.add_parser("run")
    live.add_argument("--sample", required=True)
    live.add_argument("--provider", choices=["codex", "claude", "agy", "go"], required=True)
    live.add_argument("--model", required=True)
    live.add_argument("--seed", type=int, default=4013)
    live.add_argument("--rounds", type=int, default=10)
    live.add_argument("--max-calls", type=int, required=True, help="total attempts across this case, including prior failures and interrupted calls")
    live.add_argument("--timeout", type=int, default=180)
    live.add_argument("--resume", action="store_true")
    live.add_argument("--dashboard-guard", choices=[RECOVER_DASHBOARD, LOSSLESS_DASHBOARD, LEGACY_DASHBOARD],
                      help="new Grafana runs use split-merge-v3 recovery; old checkpoints use their recorded policy")
    replay = sub.add_parser("replay")
    for parser in (live, replay):
        parser.add_argument("--data", required=True, type=Path)
        parser.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    from inventory import load_sample
    if args.command == "run":
        sample = load_sample(args.data, args.sample)
        result = run(sample, args.out, args.provider, args.model, args.rounds, args.seed, args.max_calls,
                     args.timeout, "resume" if args.resume else "run", dashboard_guard=args.dashboard_guard)
    else:
        config = read(args.out / "state.json")
        sample = load_sample(args.data, config["sample"])
        result = run(sample, args.out, config["provider"], config["model"], config["rounds"], config["seed"],
                     mode="replay")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
