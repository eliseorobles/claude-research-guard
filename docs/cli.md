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

A run fails when the score is more than 3% worse (`--tolerance`), a weight stopped learning, more than 3% fewer optimizer steps ran, or other data files were read. The canary checks each previously learning tensor, including components below 3% of total weight size. It compares disappeared names with new learners one-to-one. A tensor with no same-size replacement fails the run. A possible rename with different optimizer or learning measurements gets a review note.

Limits include the following.

- Two unrelated tensors can share the same size and behavior. Guard cannot prove a rename. Small score changes can also pass a short run.
- A data file above 64 MB is compared by size and three samples, and only the first 200 linked files that the run read are compared.
- When loader processes read the data, the canary cannot tell training reads from evaluation reads.
- The training command runs with your own permissions and is not sandboxed. Python code in the run cannot write to linked data or to the real project, but another program that it starts can.

### Automatic checks in Claude Code (`hook.py`)

At the end of a turn, the plugin checks for changes. If training or evaluation code, settings, rules or data changed, you get one message that starts with `PASS`, `CHECK` (a change that can affect results is missing from Claude's reply), `INCOMPLETE` or `FAIL`. It never blocks. The separate retry warning can appear during a turn. If a canary is set up, any code change starts it, and Claude Code waits for the result (at most 280 seconds). Linked data is watched too, even when no code changed. When everything passes and the code is committed, that commit becomes the new known-good version. A score that is more than 15% better needs your review first. The first version stays on file, so slow drift is still caught.

```sh
python3 "$guard/hook.py" set-name Sam   # Claude must begin every reply with this name
python3 "$guard/hook.py" status         # the last result in full
python3 "$guard/hook.py" accept         # you reviewed the current code; older warnings are settled
python3 "$guard/hook.py" clear-name
```

The name has to appear within the first 80 characters of a reply. It is a cheap signal: a reply without it suggests that your instructions dropped out of Claude's context, so review what changed since the last reply that had it. Settings and results are stored in `~/.research-guard` (or `$RESEARCH_GUARD_HOME`), outside your projects. To compare turns, the hook saves the state of your files as unreferenced git objects in the repository, which are never pushed and which git cleans up by itself. Untracked files whose names look like secrets are skipped, and so are untracked files above 5 MB and tracked files above 50 MB. When a skipped file changes, the message says that it was not checked, except for `.env` files and large new JSON files.

### When work stalls

The Claude Code plugin watches selected foreground tool results within each prompt. Three matching shell failures, successful test runs, reviews or research requests produce a single suggestion. Failures of one command count together even if a setup failure turns into an assertion failure. The latest error selects the hint. The detector recognizes repeated WebSearch and WebFetch calls, research agents and `guard.py research --brief` commands. A successful edit, a recognized file-changing command or recovery from a failure resets the counters. There is no change to the training verdict or known-good baseline. Use repeated measurements when they serve an experiment.

The detector keeps a bounded set of counts and fingerprints per session. It does not read the transcript, save tool output or execute commands from an error. It can miss compound shell commands, changed prompts, background jobs or edits made by other programs. A warning describes what repeated, without judging intent.

### Brainstorm with DeepSeek

When research stalls, Guard asks Claude to offer **Quick Flash**, **Five reports**, a local check or a tested fix. The hook runs locally. Choose a brainstorm to share the goal, baselines, constraints, failed attempts, relevant code and results. Use `/research-guard:brainstorm` in Claude Code or run the terminal commands below. From a source checkout, replace `research-guard` with `python3 "$guard/guard.py"`.

```sh
research-guard doctor --check-go
research-guard brainstorm "How could we improve retrieval recall without increasing latency?"
```

**Quick Flash** makes one DeepSeek V4.1 Flash request. A question alone sends no files. You can also use `-` for standard input or `--brief FILE`. Add `--repo .` for a local search of the current Git working tree. Guard ranks text excerpts by their relevance to the question. Specify a subfolder to narrow the search.

**Five reports** makes five independent requests in parallel. Each receives the same verbatim brief, any explicit evidence and its own selection of excerpts. The four Flash reports cover implementation versus goals, technical bottlenecks, architectural robustness, and scalability. V4 Pro looks at prior art, differentiation and unusual approaches. This mode consumes more subscription quota. Start with a local preview.

```sh
research-guard brainstorm --swarm --brief question.md --repo . --prepare-only
```

Check the listed files and input size. Open the printed run folder to inspect the prompts and `context.json`, which records selected line ranges and files skipped during screening. Guard reserves a relevant excerpt for each reviewer before assigning extra excerpts. It lists shared ranges under `repeated` and lines exceeding 3,000 UTF-8 bytes including their line ending under `oversized`. These notes stay local. If a skipped line matters, prepare a shorter, screened version as explicit evidence. Replace `--prepare-only` with `--expect ID` using the printed request ID. The request stops before sending if the selected content or effort changed. Without `--prepare-only`, the command makes the chosen requests immediately.

| Setting | Quick Flash | Five reports |
| --- | --- | --- |
| Model calls | One Flash | Four Flash and one Pro |
| Default input cap | 32 KiB | 96 KiB across all five prompts, including repeated text |
| Output limit | 4,096 tokens | 4,096 tokens per report |
| Effort requested | `high` | `high` |
| Result | Answer printed and saved | `index.md` links to each verified report |

Use `--max-input-bytes` for a different total input budget or `--effort max` for a higher reasoning request. Byte limits bound request sizes, not exact subscription consumption. The default timeout is 180 seconds per request. The model receipt confirms the model and billing source. Effort is the setting requested. There is no automatic retry, paid fallback or sixth summarizer call.

**What gets shared.** With `--repo`, local screening collects up to 2 MiB of eligible text from tracked and nonignored untracked files. It skips hidden paths, links, recognized credentials, common data and output folders, generated files and binaries. Guard selects excerpts from that pool. A report can miss important code. Repeat `--evidence FILE` to include essential UTF-8 files in full in every prompt. For Quick Flash only, `--base REF` switches to a Git change packet with available full text and commit messages, following the audit rules below. Review the preview for sensitive details that pattern matching can miss.

**Follow up cheaply.** Read one report or use a single Flash follow-up with the prior question and answer. Supply the original run folder for a Quick response or a single track folder from a five-report run. Reattach only the evidence you need again.

```sh
research-guard verify PATH_TO_RUN
research-guard brainstorm "Which idea is cheapest to disprove?" --follow-up PATH_TO_RUN/02-bottleneck
```

**Subscription and privacy.** Connect [OpenCode Go](https://opencode.ai/docs/console/go/) using `/connect` in OpenCode. DeepSeek requires Global regions in your workspace. Guard uses OpenCode's existing Go login and sends text directly to the Go endpoint. It leaves the global OpenCode agent and settings alone. The model IDs are `opencode-go/deepseek-v4.1-flash` and `opencode-go/deepseek-v4-pro`. `doctor` is local. `doctor --check-go` checks your allowance and Extra Usage setting without sending a prompt. Guard requires available quota and Extra Usage off before dispatch. It rejects answers without matching model and zero-balance Go receipts.

**Saved results.** By default, `~/.research-guard/brainstorms/` holds prompts, visible answers, minimal receipts and hashes. Use `RESEARCH_GUARD_HOME` or `--runs-dir` to change the location. Treat the files as private. Guard screens answers for recognizable credentials before saving them. If a report fails, the others remain available. The run exits 1 and `verify --allow-partial` checks the surviving reports. The index collects the recommendations and links. In Claude Code the caller synthesizes the results. Models have no live search or tools. Test the ideas and check current primary sources before claiming an improvement over the state of the art.

### Retry missing reports

After a partial five-report run, Claude Code offers **Keep results** or **Retry missing**. In a terminal, press Enter to stop or type `r` to retry once. On macOS, add `--dialog` to the five-report command for clickable buttons. You can also reopen an incomplete run with the following command.

```sh
research-guard brainstorm --retry PATH_TO_RUN --dialog
```

The prompt lists the missing reports, original models, effort and total input bytes. Each missing reviewer receives a shorter task, the original brief and explicit evidence, and at most the first ranked excerpt from that reviewer's saved prompt. No new project files are read. A successful answer stays local. A retry can use subscription quota. It never loops or switches models.

For scripts or a local preview, use the original run path in both commands. Review the missing reports' new `prompt.txt` files and use the request ID printed by the first command.

```sh
research-guard brainstorm --retry PATH_TO_RUN --prepare-only
research-guard brainstorm --retry PATH_TO_RUN --expect ID
```

A retry creates a fresh run with a combined index and copies the verified replies and receipts. The original run stays intact. Use `verify` on the new directory or `verify --allow-partial` if some reports still failed. For any further retry, select the newest run. The retry input limit counts only outgoing prompts. A script without a dialog or matching ID cannot dispatch a retry.

### Choose who tries a fix

In Claude Code, run **`/research-guard:fix`**. In a terminal, run **`research-guard fix`** or use the Python commands below. The interactive flow shows the latest project warning and asks what should happen, which files to share, which test failed and who should try the fix. You can cancel without sending anything.

```sh
# Run from your project root. Use the absolute path to this plugin's scripts.
guard=/path/to/claude-research-guard/skills/research-guard/scripts
python3 "$guard/guard.py" fix --show
python3 "$guard/guard.py" fix --save-check "python3 -m unittest tests.test_metrics"
python3 "$guard/guard.py" fix
```

`--save-check` replaces the list for this Git project. Repeat it on one line to save several checks. Each command runs directly, without a shell. Use paths relative to the project root so each check sees the copy. Saved checks are optional and may include custom build and lint commands. Automatic application requires a failing test run with `python -m unittest`, `python -m pytest`, `pytest` or `py.test`. Use the Python executable for your project. The pytest runner must already be installed in that environment.

Guard records the tests that actually ran using unittest or pytest callbacks. At least one test must fail on the original copy. Every test that ran normally on that copy must pass on the proposal. Extra passing tests are fine. Skips, expected failures, empty suites and a passing exit code alone cannot establish a fix. If Guard cannot identify the tests, including with custom scripts and unsupported wrappers, it shows the patch for review. Test IDs depend on a trusted project and test runner.

For a specific finding, preview the exact request locally. Use `--problem` to describe a different issue, or omit it to use the last warning. Verify that the warning belongs to this task.

```sh
python3 "$guard/guard.py" fix --prepare-only --problem "The encoder stopped learning" \
  --goal "The encoder should learn on every batch" --file train.py \
  --context tests/test_train.py --test "python3 -m unittest tests.test_train"
```

Replace `--prepare-only` with **`--launch --provider codex --expect ID`** or **`--launch --provider agy --expect ID`** to send the request to that helper once. Copy the request ID from the preview. The optional `--expect` check stops the handoff if the request or checks changed. Include `--preview` in both commands to see the suggestion without executing tests or applying it. In noninteractive use the command stays local unless you supply `--launch`. There is no automatic fallback to a second provider.

- The helper receives the problem, goal and the contents of the named files. Repeat `--file` for files it may edit and `--context` for read-only evidence. The helper has no tools. It returns a short explanation and exact text replacements. Guard rejects out-of-scope, ambiguous or overlapping edits. It checks Python and JSON syntax and looks for new local audit findings.
- Guard runs the failing test on the original, then on the proposal, then runs each saved check once. A recognized failing test from a retry warning must match the command you supplied. With no test, a test that already passes, a different test, or changes to recognized test files, Guard shows the patch first. A failed check, timeout, recognized empty suite or changed input prevents application. Only the verified changes go into the working tree. Nothing is staged or committed.
- Each check runs on a fresh copy of tracked and nonignored project files on macOS or Linux. The copy excludes Git metadata, submodules, symlinks, secret-looking filenames, Python caches and `.research-guard`. Hard links, special files and oversized inputs prevent validation. Limits are 64 MiB per file, 512 MiB total and 50,000 files. The default time limits are 120 seconds per check (`--check-timeout`) and 900 seconds for the helper (`--timeout`).
- **Use a trusted project and test commands.** A disposable copy still runs code with your account's OS permissions. Tests may execute the proposed code, read other files, contact the network or affect external services. Use `--preview` if you need to inspect the change first. File contents in the local copy can contain secrets. The outgoing request rejects known secret filenames and recognized credentials in selected files, but unusual secrets can slip through. Review the preview before sharing private material. The request limit is 128 KiB.
- The project state folder shown by `hook.py status` holds the latest warning and saved checks. Its `fixes/` folder holds each request, provider logs, response, patch when available, check logs and `result.json`. Treat them as private. Exit 0 can mean preview or applied. Look at the message or saved status. Exit 1 means no usable fix or an error, 2 means incorrect usage and 130 means interrupted.

### Check the test setup

```sh
python3 "$guard/guard.py" health
python3 "$guard/guard.py" health --process "Test App" --max-copies 1 --json
```

Check free space and whether each helper is installed. For a suspected leak, use the exact executable name before and after one test. The optional process check shows counts for your user, age of the oldest copy and summed resident memory. Shared memory can be counted more than once. A high count is a reason to inspect cleanup. Guard leaves the apps alone. Exit 1 means the count exceeds your chosen limit and 2 means incomplete or invalid input. Guard cleans up its own reviewer and check process groups on POSIX, including after normal exits. Helpers that detach into another group are outside that cleanup.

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

**Blind Git audit.** Use `guard.py audit --base main --blind --requirements /path/to/original-task.txt --prepare-only` to inspect the packet before requesting independent reviews. The requirements file is optional. Keep it outside the repo and include only the original task. Guard cannot verify who wrote it. Blind mode excludes commit messages and refuses extra briefs or evidence. Changed files and comments remain visible. Resolve disagreements with a focused test. A model that built the fix should not be its independent reviewer.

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
