# Working from the command line

All local verifiers (`audit.py`, `canary.py`, `preserve.py`, `dashboard.py`, and `guard.py --prepare-only` / `verify`) use only Python 3.9+ standard-library modules and run offline with zero API spend. External model delegation (`guard.py audit`, `crosscheck`, `review`, `research`) uses your existing local `codex` and `agy` (Google Antigravity) CLI logins.

## 1. Audit ML training, rules, and evaluation runs (`audit.py`)

Start with a zero-config scan on any repository. Add `--include-claude-memory` to inspect `~/.claude/CLAUDE.md` and matching `~/.claude/projects/*/memory/*.md` notes alongside repository files:

```sh
guard="$PWD/skills/research-guard/scripts"
python3 "$guard/audit.py" scan /path/to/project --include-claude-memory
```

For repeatable CI gates and edit loops, run the three targeted subcommands (`0` = pass, `1` = finding detected, `2` = usage/schema error, or a file too large to check completely; add `--json` for machine-readable output). Lines that start with `note:` need the owner's judgment and do not change the exit code:

```sh
# Check Python training AST + JSON config against explicit invariants:
python3 "$guard/audit.py" training train.py --config training.json \
  --trainable conditioning --trainable backbone \
  --frozen vae --frozen text_encoder \
  --cached-call text_encoder --cached-call vae.encode \
  --require-optimizer-coverage --min-resolution 1024 --min-samples 500

# Check CLAUDE.md/RULES.md, holdout release manifests, exclude lists, queue pins, and guard scopes:
python3 "$guard/audit.py" policy --policy .research-guard/policy.json --root .

# Check evaluation gates, bootstrap coverage, metric saturation, logs, and research notes:
python3 "$guard/audit.py" eval --artifact run-summary.json \
  --report research-note.md --log job-last.md
```

See the [anonymized GPU workstation field study and 17 sabotage controls](../ml-sabotage-study/) for full JSON contract schemas and reason codes.

List every change since a commit that can alter a training or evaluation result. With `--message`, exit `1` means that the text leaves out a high-risk change:

```sh
python3 "$guard/audit.py" diff main
python3 "$guard/audit.py" diff main --message summary.md
```

The list comes from comparing both versions of the code, and the message check matches words. A vague sentence can count as a mention, and a harmless rewrite can be listed.

### Test that training still works (`canary.py`)

`canary.py` trains the current code briefly and compares it with a known-good version. It runs on macOS and Linux, and your project supplies its own ML library.

```sh
python3 "$guard/canary.py" setup --command "python train.py --max_iters=100" \
  --checkpoint out/ckpt.pt --scorer score.py --link data
python3 "$guard/canary.py" run      # 0 = pass, 1 = fail, 2 = could not run
python3 "$guard/canary.py" status
```

`setup` runs the committed code and records it as known-good. Choose settings that finish in 10 to 60 seconds. `--link` names data or other ignored folders that the run needs. The scorer loads the file in `$RESEARCH_GUARD_CHECKPOINT` and prints `{"score": 2.31, "lower_is_better": true}` as its last line. The scorer always uses your project's code as it was at `setup`, so an edited metric cannot change the score.

A run fails when the score is more than 3% worse (`--tolerance`), a weight stopped learning, more than 3% fewer optimizer steps ran, or other data files were read. What it cannot do:

- Damage that costs less than that in a short run can pass.
- A data file above 64 MB is compared by size and three samples, and only the first 200 linked files that the run read are compared.
- When loader processes read the data, the canary cannot tell training reads from evaluation reads.
- The training command runs with your own permissions and is not sandboxed. Python code in the run cannot write to linked data or to the real project, but another program that it starts can.

### Automatic checks in Claude Code (`hook.py`)

The plugin's hooks run when Claude finishes a turn. If training or evaluation code, settings, rules or data changed, you get one message that starts with `PASS`, `CHECK` (a change that can affect results is missing from Claude's reply), `INCOMPLETE` or `FAIL`. It never blocks. Other work stays silent. If a canary is set up, any code change starts it, and Claude Code waits for the result (at most 280 seconds). Linked data is watched too, even when no code changed. When everything passes and the code is committed, that commit becomes the new known-good version. A score that is more than 15% better needs your review first. The first version stays on file, so slow drift is still caught.

```sh
python3 "$guard/hook.py" set-name Sam   # Claude must begin every reply with this name
python3 "$guard/hook.py" status         # the last result in full
python3 "$guard/hook.py" accept         # you reviewed the current code; older warnings are settled
python3 "$guard/hook.py" clear-name
```

The name has to appear within the first 80 characters of a reply. It is a cheap signal: a reply without it suggests that your instructions dropped out of Claude's context, so review what changed since the last reply that had it. Settings and results are stored in `~/.research-guard` (or `$RESEARCH_GUARD_HOME`), outside your projects. To compare turns, the hook saves the state of your files as unreferenced git objects in the repository, which are never pushed and which git cleans up by itself. Untracked files whose names look like secrets are skipped, and so are untracked files above 5 MB and tracked files above 50 MB. When a skipped file changes, the message says that it was not checked, except for `.env` files and large new JSON files.

## 2. Delegate independent cross-model reviews (`guard.py`)

| Route | External work | What Claude (or the caller) checks locally |
| --- | --- | --- |
| `audit` | Codex and Antigravity (Gemini) independently audit an ML/research packet for frozen trainable paths, per-step recomputation, sample starvation, broken gates, and claim-to-code mismatches (`--provider codex` or `--provider agy` runs one CLI). | Reproduce every finding with `audit.py` or a targeted local test before editing. |
| `research` | Codex researches the brief with live web search enabled. | Open primary sources, check their assumptions, and test recommendations locally. |
| `review` | Antigravity reviews a selected patch, trace, configuration, or benchmark. | Reproduce each actionable finding. |
| `crosscheck` | Codex and Antigravity each receive the identical packet in a fresh process. | Resolve disagreements with a local test. |

```sh
python3 "$guard/guard.py" doctor
python3 "$guard/guard.py" audit --base main
python3 "$guard/guard.py" audit --brief question.md \
  --evidence train.py --evidence RULES.md --evidence run-summary.json
```

`doctor` checks PATH availability. Antigravity uses `gemini-4-neon-high` by default (`--agy-model` accepts `gemini-*`). Codex uses `gpt-6.3-astra` (`--codex-model` accepts `gpt-*`) at effort `high`. Claude models are refused, because the work under review is usually Claude's. Both reviewers run at the same time, without tools, and each may take up to 900 seconds (`--timeout`). A run fails unless each CLI confirms the requested model and effort (for Antigravity, the effort is part of the model name). An audit by one reviewer is marked `partial`. Duplicate evidence basenames (such as `before/config.json` and `after/config.json`) are disambiguated automatically in the packet.

**What gets sent and saved.** Without `--base`, the runner sends only your brief and the UTF-8 contents of files named with `--evidence`. With `--base REF`, it sends every change since that commit, including uncommitted and untracked files: the diff, the full text of changed files, and the commit messages without email addresses. Files that git ignores now are never sent. Files whose names look like secrets, binary files and files that do not fit are left out and listed. Private keys, common token formats and plain passwords inside the other files are blanked and counted, but a secret in an unusual form can get through. The cap is 128 KiB (`--max-input-bytes`). Antigravity reads only the first 190,000 bytes of a packet, so a larger one is refused unless you choose `--provider codex`. After a review, the runner has Codex delete its session from this computer, because it repeats the packet, and warns you if that fails. Use `--prepare-only` to inspect `.research-guard/runs/<run>/prompt.txt` before sending. Each run records SHA-256 digests of inputs, prompt, stdout/stderr logs, and verified responses. Any reply containing NUL bytes, UTF-8 replacement floods, or runaway token degeneration is rejected automatically. Verify a completed handoff with `python3 "$guard/guard.py" verify PATH_TO_RUN` (add `--allow-partial` to verify surviving provider artifacts when one provider hit quota). [Cache walkthrough](../examples/cache-review.md) · [Live handoffs](../examples/live-handoffs.json)

## 3. Keep earlier requirements intact (`preserve.py`)

Snapshot byte-identical files and precision-preserving JSON subtrees (RFC 6901 JSON Pointer) before editing:

```sh
mkdir -p .research-guard
python3 "$guard/preserve.py" snapshot .research-guard/baseline.json \
  fixtures/expected-trace.txt --json-value training.json /encoder
python3 "$guard/preserve.py" check .research-guard/baseline.json
```

Returns `0` for a match, `1` for drift, and `2` for a baseline or usage error.

## 4. Verify and recover Grafana splits and merges (`dashboard.py`)

```sh
python3 "$guard/dashboard.py" snapshot .research-guard/dash-baseline.json dashboard.json
python3 "$guard/dashboard.py" check-split .research-guard/dash-baseline.json split/
python3 "$guard/dashboard.py" recover .research-guard/dash-baseline.json split/ recovered.json
python3 "$guard/dashboard.py" check-merged .research-guard/dash-baseline.json recovered.json
```
