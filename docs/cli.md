# Working from the command line

## Choose who does what

| Route | External work | What Claude checks in the project |
| --- | --- | --- |
| `research` | Codex researches the brief with live web search enabled. | Open the primary sources, check their assumptions, and test the recommendation. |
| `review` | Antigravity reviews a selected patch, trace, configuration, or benchmark. | Reproduce each actionable finding. |
| `crosscheck` | Codex and Antigravity each receive the identical packet in a fresh process. | Resolve disagreements with a local test. A second opinion alone establishes no speedup. |

Use one reviewer when it can answer the question. The two-reviewer route is useful when a claim is disputed or a handoff may have dropped evidence. To keep a research session advisory, say “research only” in the request. The cache example walks through an output-parity test and a count of actual encoder calls. A second example contains real replies to a three-line trace and a public research question. [Cache walkthrough](../examples/cache-review.md) · [Live handoffs](../examples/live-handoffs.json)

## Run from a checkout

Run `git clone https://github.com/eliseorobles/claude-research-guard.git` and `cd claude-research-guard`. The CLI also works directly, without Claude.

```sh
guard="$PWD/skills/research-guard/scripts"
python3 "$guard/guard.py" doctor
# From the project you want to audit, with your chosen files:
python3 "$guard/guard.py" crosscheck --brief question.md \
  --evidence training-loop.py --evidence encoder-counts.log
```

`doctor` checks what is on PATH. The provider call verifies the login and model access. Antigravity requests `gemini-4-neon-medium` by default. Use `agy models` and `--agy-model` to select another available Gemini model. Codex uses the OpenAI CLI default or `--codex-model`. A failed provider leaves the command with a nonzero exit code and preserves the other reviewer’s result.

**What gets sent.** The runner packages your brief and the complete UTF-8 contents of the files named with `--evidence`. It does not collect Git diffs or neighboring files automatically. Use `--prepare-only` to preview the current inputs locally. A subsequent live command reads its named files again. Inputs over 128 KiB are rejected in full. Use a more focused packet or set `--max-input-bytes` to change the limit. Research mode can issue web queries. Use public problem descriptions when live research needs no source code.

**What gets saved.** Each run has a separate directory under `.research-guard/runs/`. It contains the original evidence bytes, one exact prompt, raw CLI stdout and stderr, each successful final report, and a manifest of SHA-256 digests and provider outcomes. Use `python3 "$guard/guard.py" verify PATH_TO_RUN` to check a saved packet or successful handoff against its manifest. Reuse the original evidence and reports when starting a later review. The hashes detect changes relative to the local manifest. Keep an independent copy if you need an externally trusted record.

The runner starts the CLIs in empty temporary working directories. Codex requests read-only execution, disables the shell and several integrations, and disables web search for packet reviews. Antigravity requests a sandbox and strict permissions. Installed CLI and organization settings can affect isolation. Run directories may contain private evidence, model output, and session metadata. Keep them local unless you have reviewed them for sharing. This repo ignores `.research-guard/`; add that entry to a project's own ignore file if you save runs there, or pass `--runs-dir` outside the project.

## Keep earlier requirements intact

Run this before the first edit, from the project directory. Select a whole file that must stay byte-identical, or a JSON subtree whose values must survive while other fields can change. Parent directories for the baseline must exist.

```sh
mkdir -p .research-guard
python3 "$guard/preserve.py" snapshot .research-guard/baseline.json \
  fixtures/expected-trace.txt --json-value training.json /encoder
# After an edit, from the same directory:
python3 "$guard/preserve.py" check .research-guard/baseline.json
```

The checker returns 0 for a match, 1 for drift, and 2 for a baseline or usage error. It reports a change or deletion and leaves the working tree available for diagnosis. JSON object order and formatting can change. Array order and numeric values are significant. Choose a behavioral test for requirements that extend beyond stored values.
