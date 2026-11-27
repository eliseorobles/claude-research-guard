# Claude Research Guard

[![Offline checks](https://github.com/eliseorobles/claude-research-guard/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/eliseorobles/claude-research-guard/actions/workflows/check.yml)

A Claude Code skill for checking what survived an edit. Delegate research to Codex or an independent review to Google Antigravity, keep the evidence on disk, and verify the result locally. For lossless Grafana edits, the guard can also reconstruct a dashboard from its verified split files.

[Install the skill](#install) · [Reproduce the recovery](#reproduce-the-recovery) · [Explore the experiments](#experiment-index) · [Download the figure](assets/dashboard-recovery.png?raw=1)

[![Five saved model attempts on one Grafana dashboard. Checking only the dashboard ID delivered one exact merge and four altered merges. The stronger check held those four. Local recovery then rebuilt all four, bringing exact deliveries to five.](assets/dashboard-recovery.png)](dashboard-study/recovery/)

## What happened to the dashboard?

Five models split the **same** Kubernetes dashboard into files by panel type. All five splits preserved every panel and setting. When asked to put the dashboard back together, four models changed configuration or panel order. Those four valid intermediate splits made recovery possible. [Original model replies and scores](released-study/results/)

| Original merge | What changed | Original score | Final score |
| --- | --- | ---: | ---: |
| [Gemini 4 Neon Medium](dashboard-study/recovery/before/agy.json) | Added a dashboard dependency | 97.97% | [100% · recovered](dashboard-study/recovery/recovered/agy.json) |
| [Kimi K3.1 Pro](dashboard-study/recovery/before/kimi.json) | Reordered the panels | 85.44% | [100% · recovered](dashboard-study/recovery/recovered/kimi.json) |
| [Qwen4 Max](dashboard-study/recovery/before/qwen.json) | Changed dependencies and templating | 88.14% | [100% · recovered](dashboard-study/recovery/recovered/qwen.json) |
| [GPT-6 Luna](dashboard-study/recovery/before/luna.json) | Changed annotations, templating and panel order | 70.04% | [100% · recovered](dashboard-study/recovery/recovered/luna.json) |
| [Claude Opus 5.5 Medium](dashboard-study/recovery/before/opus.json) | Formatting only | 100% | 100% · original accepted |

The recovery code reads settings and panel bodies from the accepted split. It gets the **original panel ID sequence** and content fingerprints from a separate manifest. In this retrospective replay we derived that manifest from the pinned original. In a live project, take the snapshot before editing. A missing or altered split value stops recovery. [Recovery implementation](skills/research-guard/scripts/dashboard.py) · [Saved manifest](dashboard-study/recovery/baseline.json)

**Four local repairs used zero new model calls and $0 in additional model spend.** An independent comparison with the pinned source found that every recovered file had all 11 top-level metadata fields, all 12 complete panel objects and the original array order. Formatting and object-key order can vary. Each repaired file has a different byte hash from the reference. This is a software recovery result on one dashboard, with one attempt per model. [Reference dashboard](dashboard-study/recovery/reference.json) · [Per-file scores and hashes](dashboard-study/recovery/results.json)

## Reproduce the recovery

From a checkout, run one command. Python’s standard library is sufficient. Verification works offline and needs no provider account.

```sh
python3 dashboard-study/recovery/experiment.py --verify
```

The verifier reconstructs the repairs from the archived model replies and compares each output with the reference. For the stronger provenance check, the experiment guide also shows how to verify Microsoft's pinned DELEGATE-52 release and rerun its official scorer. [Methods and provenance](dashboard-study/recovery/) · [Reproduction workflow](.github/workflows/check.yml)

As a separate control, the same CLI recovered six previously successful splits on three other dashboards. Deleting one required setting from each split made all six recoveries stop without writing a file. [Positive and negative controls](tests/test_recovery_archives.py)

## Install

Run this command inside Claude Code.

```text
/plugin install research-guard --marketplace eliseorobles/claude-research-guard
```

Then give it a task in your project.

```text
/research-guard:research-guard Split this Grafana dashboard by panel type and merge it again. Preserve its settings and original panel order. Verify the final dashboard before replacing the working file.
```

The local guard uses Python 3.9+. Model-assisted research and review use the CLI accounts you choose. In a local checkout, the recovery helper takes the baseline, the directory containing the complete split, and a new output filename.

```sh
helper=skills/research-guard/scripts/dashboard.py
python3 "$helper" snapshot baseline.json original.json
# After splitting the dashboard into split/:
python3 "$helper" check-split baseline.json split/
python3 "$helper" recover baseline.json split/ reconstructed.json
```

Take the baseline while the original dashboard and its global panel order are still available. The helper accepts the classic dashboard JSON format with a top-level `panels` array and unique panel IDs. [Skill instructions](skills/research-guard/SKILL.md) · [Local checks and examples](dashboard-study/)

## Research and review

| Route | Who does what |
| --- | --- |
| `research` | Codex searches primary sources. Claude checks the evidence and tests the recommendation. |
| `review` | Antigravity reviews the brief and files you select. Claude reproduces actionable findings. |
| `crosscheck` | Both reviewers get the same packet. Claude resolves disagreements with a local test. |

The runner saves the exact prompt, selected inputs, reviewer replies, and stream logs. Use `--prepare-only` to inspect a packet before sending it. [CLI, privacy and handoff details](docs/cli.md) · [Encoder-cache walkthrough](examples/cache-review.md)

## Experiment index

| Question | Evidence |
| --- | --- |
| Can the guard rebuild a dashboard after holding a bad merge? | [Four deterministic repairs and an unchanged control](dashboard-study/recovery/) |
| Can it detect changes without rejecting a valid split? | [Archived replies, six fresh round trips and injected faults](dashboard-study/RESULTS.md) |
| Which edits passed the first guard? | [Five-model pilot on chess, Grafana and bounding-box geometry](released-study/) |
| Does a final recovery score miss errors along the way? | [A miscount in a released chess task](official-benchmark/) · [Independent recount](examples/chess-crosscheck/) |
| Can a strict parser cause drift? | [Twenty-edit relay with all intermediate replies](benchmark/results/) |

The project code is MIT-licensed. Benchmark inputs and derived files carry their upstream terms. [Project license](LICENSE) · [Data and evaluator licenses](released-study/SOURCES.md)
