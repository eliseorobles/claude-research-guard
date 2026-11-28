# Working from the command line

All local verifiers (`audit.py`, `preserve.py`, `dashboard.py`, and `guard.py --prepare-only` / `verify`) use only Python 3.9+ standard-library modules and run offline with zero API spend. External model delegation (`guard.py audit`, `crosscheck`, `review`, `research`) uses your existing local `codex` and `agy` (Google Antigravity) CLI logins.

## 1. Audit ML training, rules, and evaluation runs (`audit.py`)

Start with a zero-config scan on any repository. Add `--include-claude-memory` to inspect `~/.claude/CLAUDE.md` and matching `~/.claude/projects/*/memory/*.md` notes alongside repository files:

```sh
guard="$PWD/skills/research-guard/scripts"
python3 "$guard/audit.py" scan /path/to/project --include-claude-memory
```

For repeatable CI gates and edit loops, run the three targeted subcommands (`0` = pass, `1` = finding detected, `2` = usage/schema error; add `--json` for machine-readable output):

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

## 2. Delegate independent cross-model reviews (`guard.py`)

| Route | External work | What Claude (or the caller) checks locally |
| --- | --- | --- |
| `audit` | Codex and Antigravity (Gemini) independently audit an ML/research packet for frozen trainable paths, per-step recomputation, sample starvation, broken gates, and claim-to-code mismatches (`--provider codex` or `--provider agy` runs one CLI). | Reproduce every finding with `audit.py` or a targeted local test before editing. |
| `research` | Codex researches the brief with live web search enabled. | Open primary sources, check their assumptions, and test recommendations locally. |
| `review` | Antigravity reviews a selected patch, trace, configuration, or benchmark. | Reproduce each actionable finding. |
| `crosscheck` | Codex and Antigravity each receive the identical packet in a fresh process. | Resolve disagreements with a local test. |

```sh
python3 "$guard/guard.py" doctor
python3 "$guard/guard.py" audit --brief question.md \
  --evidence train.py --evidence RULES.md --evidence run-summary.json
```

`doctor` checks PATH availability. Antigravity requests `gemini-4-neon-medium` by default (`--agy-model` overrides). Codex uses the OpenAI CLI default (`--codex-model` overrides). Duplicate evidence basenames (such as `before/config.json` and `after/config.json`) are disambiguated automatically in the packet.

**What gets sent and saved.** The runner sends only your brief and the UTF-8 contents of files named with `--evidence` (default cap 128 KiB; override with `--max-input-bytes`). Use `--prepare-only` to inspect `.research-guard/runs/<run>/prompt.txt` before sending. Each run records SHA-256 digests of inputs, prompt, stdout/stderr logs, and verified responses. Any reply containing NUL bytes, UTF-8 replacement floods, or runaway token degeneration is rejected automatically. Verify a completed handoff with `python3 "$guard/guard.py" verify PATH_TO_RUN` (add `--allow-partial` to verify surviving provider artifacts when one provider hit quota). [Cache walkthrough](../examples/cache-review.md) · [Live handoffs](../examples/live-handoffs.json)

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
