"""Package the registered document cases and replay published replies without a provider."""

import argparse
import json
import math
from pathlib import Path
import re
import sys
import tempfile

# The benchmark directory contains a different relay module. Prefer this worker.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import forward
import inventory
import relay
import scoring

LANES = {
    "agy": ("agy", "gemini-4-neon-medium"),
    "kimi": ("go", "opencode-go/kimi-k3.1-pro"),
    "qwen": ("go", "opencode-go/qwen4-max"),
    "opus": ("agy", "claude-opus-5-5-medium"),
    "luna": ("go", "opencode-go/gpt-6-luna"),
}
PRIVATE = re.compile(
    r"(?:/(?:Users|home|private/(?:var|tmp)|tmp)/[^\s/]+|[A-Za-z]:[\\/]Users[\\/]|"
    r"~[/\\]\.|\b(?:session[_-]?(?:id|key|token)|conversation[_-]?id|"
    r"authorization|access[_-]?token|api[_-]?key)\s*[\"']?\s*[:=]|"
    r"\b(?:sk-(?:proj-|live-)?[a-z0-9_-]{16,}|gh[pousr]_[a-z0-9]{20,}|AIza[a-z0-9_-]{30,}|"
    r"(?:ses|sess|conv)_[a-z0-9_-]{12,})\b|-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    r"\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b)", re.I,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def phrases(text, width=12):
    words = re.findall(r"[\w.-]+", text.lower())
    return {tuple(words[i:i + width]) for i in range(len(words) - width + 1)}


class ReleaseScreen:
    """Reject private markers and distinctive copied distractor passages before writing."""

    def __init__(self, sample):
        start = sample["metadata"]["start_state"]
        state = next(s for s in sample["states"] if s["state_id"] == start)
        seed = relay.from_folder(sample, state["solution_folder"])
        distractors = relay.from_folder(sample, "distractor_context")
        self.names = set(distractors)
        seed_phrases = set().union(*(phrases(v) for v in seed.values()))
        self.prohibited = set().union(*(phrases(v) for v in distractors.values())) - seed_phrases
        self.short = [v.strip() for v in distractors.values() if v.strip() and len(v.split()) < 12
                      and all(v.strip() not in text for text in seed.values())]

    def check(self, reply):
        require(isinstance(reply, str) and reply.strip(), "Missing assistant reply")
        require(not PRIVATE.search(reply), "Refusing export: potential private path, credential or session identifier")
        require(not self.names.intersection(relay.parse_context_string(reply)), "Refusing a named distractor block")
        require(not any(v in reply for v in self.short) and self.prohibited.isdisjoint(phrases(reply)),
                "Refusing export: returned text overlaps a supplied distractor")


def validate_config(config, lane):
    require(lane in LANES and (config["provider"], config["model"]) == LANES[lane], "Unexpected model or route")
    require(config["sample"] in inventory.ENROLLED and config["seed"] == 4028 and config["rounds"] == 1,
            "Case not covered by the frozen two-task protocol")


def check_receipt(call, lane):
    required = {"id", "turn", "prompt_sha256", "response_sha256", "duration_seconds"}
    expected_extra = set(relay.RECEIPT_FIELDS) if LANES[lane][0] == "go" else set()
    require(set(call) == required | expected_extra, "Unexpected receipt fields")
    latency = call["duration_seconds"]
    require(type(latency) in (float, int) and math.isfinite(latency) and latency >= 0, "Invalid call duration")
    if expected_extra:
        require(call["billing_source"] == "go" and type(call["balance_cost_usd"]) in (int, float)
                and call["balance_cost_usd"] == 0 and call["reported_model"] == LANES[lane][1].split("/")[-1],
                "The Go receipt is outside the registered model or spending limit")


def scores(data, folder, sample):
    rows = relay.read(folder / "turns.json")
    inverse = scoring.archive(data, folder)
    # A missing local scorer cannot verify or generate a completed public result.
    for entry in inverse["inverse_turns"]:
        for field in ("candidate", "retained"):
            require(entry[field]["status"] not in ("unavailable", "error"), "Scorer unavailable or failed")
            # Upstream aggregates over a set. Hash-randomized iteration can change
            # the last bit of a floating-point sum between scorer subprocesses.
            metrics = entry[field].get("metrics", {})
            for key, value in metrics.items():
                if type(value) is float:
                    metrics[key] = round(value, 12)
    return forward.analyze(sample, rows), inverse


def make(data, run, lane):
    config = relay.read(run / "state.json")
    validate_config(config, lane)
    sample = inventory.load_sample(data, config["sample"])
    screen = ReleaseScreen(sample)
    responses = []
    attempts = []
    for file in sorted((run / "calls").glob("*.json")):
        c = relay.read(file)
        attempt = {"id": c["id"], "turn": c["turn"], "prompt_sha256": c["prompt_hash"], "status": c["status"]}
        require(relay.digest(c["prompt"]) == c["prompt_hash"], "Private prompt hash mismatch")
        if c["status"] == "ok":
            screen.check(c["response"])
            require(relay.digest(c["response"]) == c["response_hash"], "Private response hash mismatch")
            responses.append({"id": c["id"], "response": c["response"]})
            attempt.update(response_sha256=c["response_hash"], duration_seconds=c["duration_seconds"])
            attempt.update({field: c[field] for field in relay.RECEIPT_FIELDS if field in c})
        attempts.append(attempt)
    result = {"format": 1, "lane": lane, "config": config, "responses": responses}
    if (run / "public.json").exists():
        require(all(a["status"] == "ok" for a in attempts), "The no-retry protocol includes a failed attempt")
        result.update(status="complete", public=relay.read(run / "public.json"))
        result["forward"], result["inverse"] = scores(data, run, sample)
    else:
        status = "failed" if attempts and attempts[-1]["status"] == "error" else "incomplete"
        result.update(status=status, attempts=attempts)
    verify(data, result)
    return result


class EndOfArchive(Exception):
    pass


def verify(data, record):
    require(type(record.get("format")) is int and record["format"] == 1, "Unknown evidence version")
    config = record["config"]
    lane = record["lane"]
    validate_config(config, lane)
    sample = inventory.load_sample(data, config["sample"])
    screen = ReleaseScreen(sample)
    status = record["status"]
    common = {"format", "lane", "config", "responses", "status"}
    require(status in ("complete", "incomplete", "failed"), "Invalid case status")
    complete = status == "complete"
    require(set(record) == common | ({"public", "inverse", "forward"} if complete else {"attempts"}),
            "Unexpected public fields")
    attempts = record["public"]["calls"] if complete else record["attempts"]
    require(isinstance(attempts, list) and len(attempts) <= 3, "Recorded calls exceed fixed budget")
    if not complete:
        states = [a["status"] for a in attempts]
        require(all(s == "ok" for s in states[:-1]) and (not states or states[-1] in ("ok", "error", "started")),
                "Unexpected retry or invalid attempt status")
        require((status == "failed") == bool(states and states[-1] == "error"), "Incorrect failure label")
    replies = {}
    for response in record["responses"]:
        require(set(response) == {"id", "response"} and response["id"] not in replies, "Invalid reply entry")
        screen.check(response["response"])
        replies[response["id"]] = response["response"]
    counter = 0
    consumed = set()

    def recorded(provider, model, prompt, folder, timeout):
        nonlocal counter
        if counter == len(attempts):
            if complete:
                raise ValueError("Archived calls do not cover this relay")
            raise EndOfArchive()
        attempt = attempts[counter].copy()
        state = "ok" if complete else attempt.pop("status")
        counter += 1
        require(attempt["id"] == counter and attempt["prompt_sha256"] == relay.digest(prompt),
                "Reconstructed prompt or call order differs")
        if state != "ok":
            require(set(attempt) == {"id", "turn", "prompt_sha256"}, "Unexpected failed request fields")
            require(attempt["turn"] == (1 if counter == 1 else 2), "Unexpected failed request turn")
            raise EndOfArchive()
        check_receipt(attempt, lane)
        reply = replies[counter]
        require(attempt["response_sha256"] == relay.digest(reply), "Returned text digest differs")
        consumed.add(counter)
        (folder / "response.md").write_bytes(reply.encode("utf-8"))
        return {"status": "ok", "duration_seconds": attempt["duration_seconds"],
                **{k: attempt[k] for k in relay.RECEIPT_FIELDS if k in attempt}}

    with tempfile.TemporaryDirectory(prefix="pilot-replay-") as temp:
        folder = Path(temp) / "run"
        try:
            relay.run(sample, folder, config["provider"], config["model"], rounds=1, seed=4028, maximum=3,
                      editor=recorded, dashboard_guard=config.get("dashboard_guard", relay.LEGACY_DASHBOARD))
        except EndOfArchive:
            require(not complete, "Missing calls in completed archive")
        require(relay.read(folder / "state.json") == config, "Frozen configuration mismatch")
        require(len(attempts) == counter and consumed == set(replies), "Unexpected or missing responses")
        if complete:
            require(relay.read(folder / "public.json") == record["public"], "Derived outcomes or hashes differ")
            fwd, inv = scores(data, folder, sample)
            require(fwd == record["forward"] and inv == record["inverse"], "Scores differ from replay")
        else:
            for attempt in attempts:
                call = relay.read(folder / "calls" / f"{attempt['id']:03d}.json")
                require(call["turn"] == attempt["turn"], "Partial archive turn differs")
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    pack = sub.add_parser("pack", help="screen and verify a private run, then write the public evidence")
    pack.add_argument("--lane", choices=LANES, required=True)
    pack.add_argument("--run", type=Path, required=True)
    pack.add_argument("--out", type=Path, required=True)
    validate = sub.add_parser("verify", help="reconstruct the prompts and score one or more public cases offline")
    validate.add_argument("cases", type=Path, nargs="+")
    for p in (pack, validate):
        p.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "pack":
        result = make(args.data, args.run, args.lane)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        relay.store(args.out, result)
        print(f"{args.lane} {result['config']['sample']}: {result['status']}")
    else:
        for case in args.cases:
            print(f"{case}: {verify(args.data, relay.read(case))}")


if __name__ == "__main__":
    main()
