# Dashboard guard before and after

This page records the detection experiment in version 0.2.0. Version 0.3.0 subsequently reconstructed all four held merges from their verified splits and the saved panel sequence, without another model call. [Recovery results, files and replay command](recovery/)

The original guard checked the dashboard UID and the output filenames. A merge could pass while changing dependencies, variables, annotations, or the order in which panels appear. The new guard fingerprints the accepted dashboard **before the split**. It verifies the settings and every panel during the split, then checks the original global panel order when a merge is proposed. The editing model never receives the private baseline.

**The fix caught four previously missed regressions without rejecting a valid saved edit.** Kimi and Qwen then each split and merged three new dashboards exactly. All six fresh runs passed under both guards, with twelve Go subscription calls and $0 in balance charges. [Before-and-after table and raw replies](RESULTS.md)

## Saved DELEGATE-52 replies

We replayed the same ten proposals from the earlier Grafana case, with an independent semantic comparison against the accepted dashboard. No models were called for this part. Both guards saw the same five valid splits, so the same five inverse proposals remained reachable. [Inputs, scores and model replies](../released-study/results/) · [Machine-readable before and after](results/saved.json)

| Saved result | Original UID guard | New dashboard guard |
| --- | ---: | ---: |
| Valid proposals accepted | 6 of 6 | 6 of 6 |
| Defective merges caught | 0 of 4 | 4 of 4 |
| Defective dashboards delivered | 4 | 0 |
| Exact dashboards delivered | 1 | 1 |
| Cases held at a valid split | 0 | 4 |

Gemini changed dashboard dependencies. Kimi changed only panel order. Qwen changed dependencies and templating. GPT-6 Luna changed annotations, templating and panel order. The new guard caught all four and accepted the exact Opus dashboard despite formatting differences. A held merge requires a corrected proposal. Holding it prevents delivery of a damaged dashboard and earns no credit for a completed merge.

## Fresh evidence

The three purpose-built fixtures include interleaved panel types and nested options. Both models got every live split and merge right. Their merge instructions gave a recoverable ordering rule, which made the fresh cases easier than the original task. These runs show that the new guard accepted these correct transformations; they provide no estimate of the frequency of model errors. [Frozen protocol](fresh/) · [Six model transcripts](fresh/results/)

We also injected two known faults per fixture offline: one nested setting change and one panel-order change. The original guard caught zero of six. The new guard caught all six, and both guards accepted all three unchanged controls. These deliberately corrupted copies are supplemental checks, separate from the live model outcomes. [Faults, expected outcomes and actual decisions](results/fault-controls.json)

## Use the guard

Use this check for **representation-preserving Grafana splits and merges** with a top-level `panels` array and unique panel IDs. Take the baseline from an accepted dashboard while its cross-group ordering is still known. The baseline stores metadata and panel fingerprints, types, and ordered IDs. Keep it outside the directory containing split outputs.

```sh
helper=skills/research-guard/scripts/dashboard.py
python3 "$helper" snapshot baseline.json dashboard.json
python3 "$helper" check-split baseline.json staged-split
python3 "$helper" check-merged baseline.json candidate-dashboard.json
```

The split check accepts array group files and the `{"panels":[...]}` wrapper. A correct optional `panel_order` array in `base.json` can carry ordering across groups. The merged document must restore the original metadata, every complete panel object, and their original sequence. JSON formatting and object-key order do not affect the result. Exit 0 accepts an artifact, exit 1 rejects it, and exit 2 reports a baseline or usage error. The Claude Code skill runs these checks against staged files before replacing the working dashboard. [Skill instructions](../skills/research-guard/SKILL.md)

## Reproduce the saved comparison

With the pinned Microsoft dataset and dependencies from the earlier study installed, run this from the repository root. The replay verifies the original public archives before deriving either guard's decisions.

```sh
python3 dashboard-study/replay.py --data /path/to/delegate52.jsonl --verify dashboard-study/results/saved.json
python3 dashboard-study/report.py --check
python3 dashboard-study/fault_controls.py --check
```

[Dataset and environment setup](../released-study/#replay-from-a-checkout) · [Regression tests](../tests/test_dashboard.py)
