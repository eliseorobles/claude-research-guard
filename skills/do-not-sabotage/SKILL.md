---
name: do-not-sabotage
description: Audit ML training loops, research pipelines, CLAUDE.md/AGENTS.md/RULES.md files, local Claude memories, and evaluation gates for silent sabotage, frozen conditioning, sample/resolution starvation, per-step encoder recomputation, broken gates, deceptive notes, and unapproved restrictions. Cross-check with Codex and Gemini (Antigravity) and apply verified fixes.
---

# Do Not Sabotage — ML Training & Research Integrity Guard

Use this skill whenever the user suspects silent ML training degradation, claim-to-code mismatches, stale `CLAUDE.md` / `RULES.md` / `~/.claude` memory restrictions, or evaluation/Stage-0 pipeline traps, or asks to audit and fix an ML or research repository.

Never invent unrequested license, rate-limit, dataset, or model-shipping restrictions. Distinguish verified code/config/metric defects from unverified hypotheses, keep raw evidence on disk, and verify every repair with a deterministic local check.

## 1. Run a zero-config local scan first

Start with a deterministic, zero-model-call scan of the repository (and `~/.claude` project memories when the user wants local agent memories audited):

```sh
guard="${CLAUDE_SKILL_DIR}/../research-guard/scripts"
python3 "$guard/audit.py" scan . --include-claude-memory --json
```

Inspect every flagged file and line number against the owner's explicit decisions (`DECISIONS.md`, briefs, or prompt instructions):

- **Training hazards (`detached_module_in_step`, `gradients_cleared_before_step`, `optimizer_misses_model`, `validation_uses_training_data`, `hardcoded_data_cap`, and the notes `selective_grad_freeze` and `uncached_encoder_in_step`)**: Verify whether any module supposed to train has `requires_grad=False`, `named_parameters()` exclusion filters, `.detach()`, `torch.no_grad()` / `inference_mode()` on the forward path, optimizer omission, uncached encoder calls inside `.backward()`/`.step()` loops, or dataset/resolution truncation.
- **Policy & memory drift (`released_item_excluded`, and the notes `policy_restriction_clause` and `memory_restriction_clause`)**: Remove unprompted `"research-only"`, `"never shipped"`, `"never in a product"`, `"not fetched unless"`, or collection/delegation blocks that contradict owner approvals. Remove already-released split IDs from active holdout/exclude files.
- **Corrupted outputs (`output_degeneration`)**: Flag exit-0 logs with NUL bytes, UTF-8 replacement floods, or runaway token-repetition loops rather than treating exit status `0` as valid completion.

## 2. Lock strict contracts for training, policy, and evaluation

Turn the owner's intended invariants into repeatable local gates that return `0` on pass and `1` on regression:

```sh
# Verify training loop and config invariants:
python3 "$guard/audit.py" training train.py --config training.json \
  --trainable conditioning --trainable backbone \
  --frozen vae --frozen text_encoder \
  --cached-call text_encoder --cached-call vae.encode \
  --require-optimizer-coverage --min-resolution 1024

# Verify rules, release manifests, exclude lists, queue pins, and guard scopes:
python3 "$guard/audit.py" policy --policy .research-guard/policy.json

# Verify evaluation gates, bootstrap intervals, metrics, logs, and research notes:
python3 "$guard/audit.py" eval --artifact run-summary.json \
  --report research-note.md --log job-last.md
```

Check specifically for self-inflicted evaluation traps before concluding a baseline won:

1. **Zero-eval / idle-GPU runs**: Reject `BLOCKED` or `PARTIAL` runs with `evaluated_items == 0` or `0%` GPU utilization on GPU workloads.
2. **Impossible reference gates**: Run quality floors on clean ground-truth reference inputs first; if the reference fails its own gate, fix the reference calibration before queuing sweeps.
3. **Two-sided bootstrap coverage ceilings**: Do not reject conservative confidence intervals (`98.8%` empirical coverage on a `95%` target) against arbitrary upper ceilings (`97%`), and account for Monte Carlo binomial standard error near hard floors (`1859/2000` vs `93.0%`).
4. **Penalty-saturated primary metrics**: When missing-item sentinel penalties on unsupported cases dominate aggregates, report support fraction and per-stratum error separately so real stratum wins are not buried.
5. **Claim-to-artifact parity**: Never write `"RESULT: PASS"`, `"trained conditioning"`, or unqualified `"Retain baseline"` in a research note unless the structured artifact establishes it.

Before editing, snapshot untouched files and accepted JSON subtrees so repairs cannot cause collateral drift:

```sh
mkdir -p .research-guard
python3 "$guard/preserve.py" snapshot .research-guard/baseline.json \
  --json-value training.json /encoder
```

A scan reads code without running it. Also list every change since the last version you trust, and test that training still works:

```sh
python3 "$guard/audit.py" diff REF
python3 "$guard/canary.py" run      # after a one-time: canary.py setup --command ... --checkpoint ... --scorer ...
```

`canary.py` compares a short real training run with a known-good version, using a scorer that the edited code cannot change. If none is set up, say that the results were not tested.

## 3. Match the check to the risk

Use the smallest test that can settle the question. If the same test keeps failing to start, check the environment with `guard.py health` before adding more reviews. For visual changes, inspect the running result. Finish a coherent change before handing it off.

For consequential or disputed results, permissions and private data, or when the user asks for a cross-check, use authorized independent reviewers. A blind Git audit omits commit messages and separate worker summaries. Give only the original requirements in a file outside the repo. Comments and changed files remain visible. Use a brief and `--evidence` for other artifacts. Each review can take several minutes.

```sh
python3 "$guard/guard.py" doctor
python3 "$guard/guard.py" audit --base REF --blind --requirements /path/to/original-task.txt
python3 "$guard/guard.py" audit --brief .research-guard/audit-brief.md \
  --evidence train.py --evidence RULES.md --evidence run-summary.json
```

Read the saved reviewer reports in the printed `.research-guard/runs/...` directory, verify hashes with `guard.py verify` (or `guard.py verify --allow-partial` if one provider hit quota), and resolve any disagreement between reviewers with a minimal local measurement.

## 4. Remediate and verify

Show the finding and its impact in plain language. If the research is stuck, offer `/research-guard:brainstorm` for one Flash reply or five parallel Flash and Pro reports on OpenCode Go, another local check, or `/research-guard:fix` for a tested Codex or Antigravity fix. Wait for the user's choice before sending any evidence. A warning never authorizes a handoff. The helper that wrote the change cannot sign it off. With no failing test, show its proposal first.

Apply confirmed fixes within the user's scope. Keep changes to personal memories subject to their authorization. Repeat the relevant audit and preservation checks, then run the affected tests. Reserve broad suites for release or when required by the project or change. Report the before and after measurements and saved run directory.
