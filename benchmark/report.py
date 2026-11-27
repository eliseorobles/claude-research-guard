"""Build the public run table by replaying the checked-in live transcripts."""

import argparse
import json
import re

from controls import run_controls
from relay import HERE, PROTECTED, evaluate, expected, parse, replay_or_run, similarity, state_text, tree

RESULTS = HERE / "results"
PROVIDERS = ("agy", "claude", "codex")


def embedded_object(response):
    """Recover a single fenced JSON answer or a leading JSON object plus prose."""
    blocks = re.findall(r"^```(?:json)?[ \t]*\r?\n(.*?)^```[ \t]*\r?$", response,
                        re.DOTALL | re.IGNORECASE | re.MULTILINE)
    if len(blocks) == 1:
        text = blocks[0]
    elif not blocks and response.lstrip().startswith("{"):
        stripped = response.lstrip()
        try:
            _, end = json.JSONDecoder().raw_decode(stripped)
        except ValueError:
            return None
        tail = stripped[end:].strip()
        if not tail or tail.startswith(("{", "[", "```")):
            return None
        text = stripped[:end]
    else:
        return None
    try:
        result = parse(text)
    except (ValueError, RecursionError):
        return None
    return result if isinstance(result, dict) else None


def inspect_proposals(trial, scored, policy, seed):
    calls = json.loads((trial / "transcript.json").read_text(encoding="utf-8"))["calls"]
    invalid = changed = recovered = met = complete = 0
    final_similarity = 0
    for row in scored["turns"]:
        if row["policy"] != policy:
            continue
        answer = calls[row["call"] - 1]["response"]
        target = expected(seed, row["task"], row["direction"] == "inverse")
        try:
            obj = parse(state_text(answer))
        except (ValueError, RecursionError):
            obj = None
        if not row["protected_pass"]:
            if isinstance(obj, dict):
                changed += 1
            else:
                invalid += 1
                obj = embedded_object(answer)
                if obj is not None and all(
                    key in obj and dict(tree(obj[key])) == dict(tree(seed[key])) for key in PROTECTED
                ):
                    recovered += 1
                    if evaluate(json.dumps(obj), seed, target)["target_matches_oracle"]:
                        met += 1
        field, required = target
        complete += similarity({**seed, field: required}, obj) == 1
        final_similarity = similarity(seed, obj)
    return (invalid, changed, recovered, met), complete, final_similarity


def generate():
    lines = [
        "# Live relay results",
        "",
        "Each provider edited the same synthetic manifest through ten forward/inverse pairs. "
        "Within a provider, both policies received the same returned candidate whenever the input prompts matched. "
        "One trajectory per model gives a descriptive result on this fixture.",
        "",
        "| Editor | Policy | Calls across both policies | RS@20 | Exact round trips | Forward targets met | Inverse targets met | Adopted edits | Protected check failures |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    trajectories = []
    failures = []
    extracted_scores = []
    seed = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    for provider in PROVIDERS:
        trial = RESULTS / provider
        policies = replay_or_run(trial)
        scored = json.loads((trial / "scores.json").read_text(encoding="utf-8"))
        for policy, stats in policies.items():
            counts, complete, final_score = inspect_proposals(trial, scored, policy, seed)
            extracted_scores.append(f"| {scored['model']} | {policy} | {complete}/20 | {final_score:.2%} |")
            if sum(counts[:2]) != stats["protected_failures"]:
                raise ValueError("Failure classification disagrees with the live gate")
            numbers = " | ".join(map(str, counts))
            failures.append(f"| {scored['model']} | {policy} | {numbers} |")
            rs = stats["rs_at_turn"]
            model = scored["model"]
            lines.append(
                f"| [{model}]({provider}/transcript.json) | {policy} | {scored['calls']} | "
                f"{rs['20']:.2%} | {stats['exact_round_trips']}/10 | {stats['forward_targets_met']}/10 | "
                f"{stats['inverse_targets_met']}/10 | {stats['adopted_turns']}/20 | {stats['protected_failures']}/20 |"
            )
            scores = " | ".join(f"{rs[str(k)]:.1%}" for k in range(2, 21, 2))
            trajectories.append(f"| {model} | {policy} | {scores} |")
    lines.extend([
        "",
        "A protected check failure holds the previous document in the guarded arm. "
        "Task counts credit only adopted candidates that meet the named field's expected state. "
        "An inverse edit can recover the seed even when the forward edit failed, so read both counts alongside RS.",
        "",
        "## Reconstruction after each inverse edit",
        "",
        "| Editor | Policy | RS@2 | RS@4 | RS@6 | RS@8 | RS@10 | RS@12 | RS@14 | RS@16 | RS@18 | RS@20 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *trajectories,
        "",
        "## Why the protected check failed",
        "",
        "| Editor | Policy | Invalid serialized document | Valid object with protected damage | Invalid replies containing an intact protected object | Of those, target field matches |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
        *failures,
        "",
        "The final two columns are a post-hoc diagnostic. They extract a single fenced JSON object, or a leading "
        "JSON object followed by prose, from a reply rejected by the live parser. An extracted object qualifies "
        "when both protected fields match the seed. The diagnostic analyzes recorded proposals and leaves the "
        "actual trajectories intact. A fresh relay with a more permissive parser could produce different later edits.",
        "",
        "## Content of the recorded proposals after extraction",
        "",
        "| Editor | Policy supplying the input | Whole proposals matching every intended field | Final proposal similarity to seed |",
        "| --- | --- | ---: | ---: |",
        *extracted_scores,
        "",
        "This diagnostic scores each recorded candidate against the entire expected manifest after its scheduled edit. "
        "It uses directly parsed output when available and otherwise tries the extraction described above. "
        "Claude’s unguarded final answer contains an exact reconstruction inside a reply the live parser rejected. "
        "Holding earlier proposals in its guarded branch changed the documents supplied to later edits.",
        "",
        "The ten deterministic controls exercise the shipped preservation checker independently of model behavior. "
        "Six deliberately invalid or protected-content-changing candidates failed. Four passed, including a deliberately "
        "damaged field outside the protected scope. [Control decisions](controls.json)",
        "",
        "The per-turn scores record candidate and retained state separately. "
        "[Antigravity scores](agy/scores.json) · [Claude Code scores](claude/scores.json) · "
        "[Codex scores](codex/scores.json) · [Protocol and commands](../README.md)",
        "",
    ])
    if run_controls() != json.loads((RESULTS / "controls.json").read_text(encoding="utf-8")):
        raise ValueError("Published control run differs from local execution")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the published table differs")
    args = parser.parse_args()
    table = generate()
    path = RESULTS / "README.md"
    if args.check:
        if path.read_text(encoding="utf-8") != table:
            raise SystemExit("Published table differs from replay")
        print("Verified recorded prompts, scores, controls and the results table.")
    else:
        path.write_text(table, encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
