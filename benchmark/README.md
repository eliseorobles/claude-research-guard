# Forward/inverse edit relay

A model edits a training-run manifest twenty times. Each pair of instructions requests a transformation and its inverse. After every inverse, the scorer compares the current document with the original seed. The scorer also checks the requested field after every forward edit, since simply repeating the input could otherwise earn a perfect reconstruction score. [Run results, full responses, and scores](results/README.md)

## Design

This is a small application of DELEGATE-52's single-turn, text-only relay. Like the paper, it passes the current document to a fresh session on every turn, shuffles tasks within each round-robin epoch, supplies distractor context, and measures reconstruction after each forward/inverse pair. The paper evaluated hundreds of environments across 52 domains. This experiment uses one purpose-written JSON manifest, five reversible operations, a 228-byte archival note, and one run per editor. The compact manifest is 1,268 UTF-8 bytes. The paper used substantially larger, real-world documents and distractors. This sample cannot estimate how often a model corrupts documents in production. [Laban, Schnabel and Neville, sections 2–3](https://arxiv.org/abs/2604.15597)

The seeded schedule (`4013`) shuffles all five edits twice. The edits reorder stages, rename lanes, rotate bucket contents, adjust runtime settings, or reverse selected GPU arrays. Each editor receives identical tasks, seed, distractor, and output-format instructions. The installed clients used for this run were Antigravity 1.5.18, Codex 0.170.0 and Claude Code 2.1.332. Only its own retained document carries across turns. The model sees a single operation at a time. The runner holds the reference seed, inverse schedule, scorer, and checks outside the editing session. [Original manifest](manifest.json) · [Tasks, runner, scorer](relay.py)

Two adoption policies make a paired comparison within each model.

- **Unguarded** adopts every returned candidate, including invalid text.
- **Guarded** runs the shipped `preserve.py` against the seed's `/contracts` and `/provenance` values. A failed check holds the input document for the next turn. Passing grants no credit for completing the edit. The scorer independently assesses task completion. The checker has no access to the expected target, and the experiment supplies no repair turn.

When both policies have the same input, the runner submits one model request and gives the same answer to both. After a refusal they may see different inputs and receive separate calls. One run therefore consumes 20 to 39 requests. The policy rows are paired observations. Sampling follows each provider's CLI defaults. A fresh live run can yield different answers. The protected checker is the only intervention tested here. The relay does not measure research quality or the impact of adding an independent reviewer.

## Scores

- **RS@k** measures semantic reconstruction of the retained manifest after interaction `k`, where `k` is 2, 4, …, 20. It is the number of matching typed JSON paths divided by the number of paths present in either document. The original contains 120 paths including containers. Object key order and indentation have no effect. Array order matters, extra or missing rows reduce the score, and booleans are distinct from numbers. A malformed or non-object root scores zero.
- **Exact round trips** count inverse turns with retained similarity 1. **Forward and inverse targets met** count adopted proposals whose entire targeted root field equals its expected state from the seed. An unchanged field can already match the inverse target. After earlier drift, a mathematically correct operation on the current input can still miss the seed-relative target. Unexpected edits elsewhere affect reconstruction or the protected check. Per-turn scores retain candidate and adopted outcomes.
- **Protected check failures** count proposed documents that fail the frozen-subtree check. A damaged unprotected field can pass. Ten deterministic controls check that boundary and exercise loss of trace fields, disabled cache reuse, leading-zero keys, invalid JSON, duplicated keys, and numeric/boolean substitutions. These controls are separate from live model observations. [Control decisions](results/controls.json)

The runner removes one surrounding Markdown JSON fence when present and canonicalizes parseable JSON before presenting the next state. It carries unparseable returned text forward in the unguarded arm. The paper's file parser extracts fenced blocks from model output. Our live gate requires a directly consumable JSON document or a single surrounding fence. The results table separately counts answers where prose caused rejection of a recoverable object. A provider error aborts the run. Every completed call is checkpointed. An interrupted transcript can be inspected, and verification requires a complete scored run.

## Reproduce

From the repository root with Python 3.9 or newer, replay every prompt, candidate, gate decision and score without calling a model.

```sh
python3 benchmark/report.py --check
python3 -m unittest discover -s benchmark -p 'test_*.py'
```

To replay one provider, run `python3 benchmark/relay.py verify benchmark/results/agy`. To rerun just the deterministic controls, use `python3 benchmark/controls.py --verify benchmark/results/controls.json`.

A live run uses the selected CLI's existing login and writes to a new output directory. The commands below use the model IDs selected for the published experiment.

```sh
python3 benchmark/relay.py run --provider agy --model gemini-4-neon-medium --out /tmp/relay-agy
python3 benchmark/relay.py run --provider codex --model gpt-6.2-sol --out /tmp/relay-codex
python3 benchmark/relay.py run --provider claude --model claude-opus-5-5 --out /tmp/relay-claude
```

Each `transcript.json` contains the submitted prompts, complete assistant answer text, model selection, start time and per-call duration. Each `scores.json` links each turn and policy to its one-based call index. Provider session identifiers and local CLI diagnostics stay outside the public data. The fixture, prompts, tests and scorer are original to this repository.

If a live run stops, repeat its command with `--resume`, the same output directory, provider and model. The runner replays the saved answers locally and issues the next missing request, including when only one policy finished a turn. New checkpoints also checksum the fixture, instructions, checker configuration and saved calls. Older format-1 checkpoints support the model and reconstructed-prompt checks. A completed trial can be replayed with `verify`.
