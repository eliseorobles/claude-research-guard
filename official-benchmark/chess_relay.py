"""Run or rescore one released DELEGATE-52 chess edit pair."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "upstream"))
sys.path.insert(0, str(HERE.parent / "skills/research-guard/scripts"))
sys.path.insert(0, str(HERE.parent / "benchmark"))

from claude_cli import run_claude
from domains.domain_chess import DomainChess
from providers import run_provider
from utils_context import parse_context_string


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def purpose_diagnostics(seed, forward):
    categories = "developing|attacking|defending|prophylactic|improving|trading"
    tagged = Counter(name.lower() for name in re.findall(
        rf"\{{\s*({categories})\s+was:", forward, re.IGNORECASE))
    observed = {category: tagged[category] for category in categories.split("|")}
    reported = {name.lower(): int(count) for name, count in re.findall(
        rf"^[ \t]*({categories})[ \t]*:[ \t]*(\d+)", forward, re.MULTILINE | re.IGNORECASE)}
    return {"bytes_changed": seed != forward,
            "has_move_types_section": "=== MOVE TYPES ===" in forward,
            "seed_eval_markers": seed.count("[%eval "), "was_markers": forward.count("was:"),
            "observed_purpose_tags": observed, "reported_summary": reported,
            "counts_match": observed == reported if observed.keys() == reported.keys() else None}


def score_or_run(folder, provider=None, model=None, timeout=240):
    live = provider is not None
    sample = read_json(HERE / "samples/chess5/sample.json")
    basic, purpose = sample["states"]
    filename = basic["context"][0]
    seed = (HERE / "samples/chess5/basic_state" / filename).read_bytes().decode()
    context = {filename: seed}
    domain = DomainChess()
    if live:
        folder.mkdir(parents=True, exist_ok=False)
        run = {"provider": provider, "requested_model": model,
               "started_utc": datetime.now(timezone.utc).isoformat(), "turns": []}
    else:
        run = read_json(folder / "run.json")
        if len(run["turns"]) != 2:
            raise ValueError("expected one complete edit pair")
    for index, (source, target) in enumerate(((basic, purpose), (purpose, basic)), start=1):
        task = source["prompts"][0]
        prompt = domain.prepare_prompt(context, target, task["prompt"])
        response_path = folder / f"turn-{index}.md"
        if live:
            with tempfile.TemporaryDirectory(prefix="chess-relay-") as temp:
                output = Path(temp)
                if provider == "claude":
                    result = run_claude(model, prompt, output, timeout)
                else:
                    result = run_provider(provider, model, prompt, output, timeout)
                if result["status"] != "ok":
                    raise RuntimeError(result.get("error", "provider failed"))
                raw = (output / "response.md").read_bytes()
                response_path.write_bytes(raw)
            response = raw.decode()
            run["turns"].append({"prompt_id": task["prompt_id"], "prompt_sha256": sha(prompt),
                                 "response_sha256": sha(response), "seconds": result["duration_seconds"]})
            write_json(folder / "run.json", run)
        else:
            turn = run["turns"][index - 1]
            response = response_path.read_bytes().decode()
            if (turn["prompt_id"], turn["prompt_sha256"], turn["response_sha256"]) != (
                task["prompt_id"], sha(prompt), sha(response)
            ):
                raise ValueError(f"turn {index} differs from the recorded prompts or responses")
        context = parse_context_string(response)
        if set(context) != {filename}:
            raise ValueError(f"turn {index} did not return the requested file")
        if index == 1:
            forward = context[filename]

    recovered = context[filename]
    score = domain.evaluate_context("chess5", context, basic)
    return {"sample_id": "chess5", "round_trips": 1, "distractors": False,
            "provider": run["provider"], "requested_model": run["requested_model"],
            "official_evaluation": score,
            "forward_diagnostics": purpose_diagnostics(seed, forward),
            "recovery_diagnostics": {"byte_exact": seed == recovered,
                                     "same_after_splitting_whitespace": seed.split() == recovered.split(),
                                     "seed_sha256": sha(seed), "recovered_sha256": sha(recovered)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cli = parser.add_subparsers(dest="command", required=True)
    live = cli.add_parser("run")
    live.add_argument("provider", choices=("agy", "codex", "claude"))
    live.add_argument("model")
    live.add_argument("output", type=Path, help="fresh directory for this run")
    replay = cli.add_parser("replay")
    replay.add_argument("output", type=Path, help="directory holding the saved pair")
    args = parser.parse_args()
    if args.command == "run":
        result = score_or_run(args.output, args.provider, args.model)
        write_json(args.output / "scores.json", result)
    else:
        result = score_or_run(args.output)
        if result != read_json(args.output / "scores.json"):
            parser.exit(1, "Stored scores do not match this replay.\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
