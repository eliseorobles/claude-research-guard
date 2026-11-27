# Claude Research Guard

Keep working in Claude Code. Ask Codex to research a question, ask Gemini through Google Antigravity to audit a change, or give both reviewers the same evidence. Claude applies the requested changes and runs the local tests. A separate preservation check catches unintended changes to files or JSON values you expect to survive later edits.

**Dashboard guard 0.2.0.** The skill now captures settings, panel contents and global panel order before a lossless Grafana split. On the original five model outputs it blocked all four altered merges, accepted the exact merge, and accepted all five valid splits. Kimi and Qwen then completed six additional exact round trips, all accepted. [Before-and-after decisions and transcripts](dashboard-study/RESULTS.md) · [Use the dashboard guard](dashboard-study/)

**Five-model pilot.** Claude Opus, Gemini, Kimi, Qwen and GPT-6 Luna each completed two DELEGATE-52 edit pairs and a vision-annotation task. The guard accepted every live edit. Dashboard reconstruction ranged from 70.04% to 100% despite all five models recovering every panel body. The published answers show the lost settings and order, the actual funding routes, and how to reproduce each score. [Findings and scope](released-study/) · [Guard on/off results](released-study/results/)

On a released DELEGATE-52 chess task, all three models recovered all 126 half-moves. One forward edit still contained three incorrect counts that disappeared when the inverse edit removed the summary. Both reviewers independently identified the three errors when given the forward document and asked to recount it. [Chess results](official-benchmark/) · [Review packets and replies](examples/chess-crosscheck/) · [20-edit relay](benchmark/results/)

## Install in Claude Code

```text
/plugin install research-guard --marketplace eliseorobles/claude-research-guard
```

Then try this in your project:

```text
/research-guard:research-guard Audit whether my frozen encoder really caches repeated captions. Use Antigravity to review the loop and the trace. Measure the encoder calls and check output parity before changing the implementation.
```

The skill needs Python 3.9+ and the CLI for each reviewer you choose. Sign in to `codex` or `agy` using the account you normally use. The runner introduces no API-key setup. We tested Codex CLI 0.170.0, Antigravity CLI 1.5.18, and Claude Code 2.1.332 on macOS. Account model availability, provider quotas, and CLI flags can change. [Codex CLI](https://developers.openai.com/codex/cli/) · [Antigravity CLI](https://antigravity.google/docs/cli/headless/) · [Claude Code skills](https://code.claude.com/docs/en/skills)

## Choose who does what

| Route | External work | What Claude checks in the project |
| --- | --- | --- |
| `research` | Codex researches the brief with live web search enabled. | Open the primary sources, check their assumptions, and test the recommendation. |
| `review` | Antigravity reviews a selected patch, trace, configuration, or benchmark. | Reproduce each actionable finding. |
| `crosscheck` | Codex and Antigravity each receive the identical packet in a fresh process. | Resolve disagreements with a local test. A second opinion alone establishes no speedup. |

Use one reviewer when it can answer the question. The two-reviewer route is useful when a claim is disputed or a handoff may have dropped evidence. To keep a research session advisory, say “research only” in the request. The cache example walks through an output-parity test and a count of actual encoder calls. A second example contains real replies to a three-line trace and a public research question. [Cache walkthrough](examples/cache-review.md) · [Live handoffs](examples/live-handoffs.json)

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

## Benchmark

We ran two experiments using the forward/inverse method from DELEGATE-52. Each model saw the current document in a fresh session on every edit. The seed and answer key stayed with the evaluator during inverse edits. [Original paper](https://arxiv.org/abs/2604.15597)

- **20 edits of a training manifest.** A guarded and an unguarded workflow attempt ten reversible edit pairs. We score the document after each pair and report how many requested edits each workflow actually completed. The guard holds the last accepted document when a candidate breaks its preservation check. [Protocol](benchmark/) · [Scores, failures, and transcripts](benchmark/results/)
- **One released chess task.** We ran the authors’ original edit pair on the public `chess5` game and used their chess evaluator. We also compared the restored file byte for byte and checked the forward summary against its own annotations. [Results, source revisions, licenses, and replay commands](official-benchmark/)

On the manifest, extracting the JSON document from each unguarded reply yielded the entire intended document on all 20 turns for each model. The strict parser rejected 18 otherwise correct Claude answers that included commentary. Holding the previous document after rejections changed the inputs to later edits. Claude’s guarded run ended with just 2 of 20 proposed documents matching the intended state after extraction. This is why the skill checks the actual file and keeps reviewer commentary in the handoff. [Parser diagnostics and recorded candidates](benchmark/results/)

Both experiments use one run per model on each fixture. They measure editing behavior and the effects of the specified checks. They cannot establish model intent or a general model ranking.

## Development

```sh
python3 -m unittest discover -s tests -v
claude plugin validate --strict .
```

The offline tests use fake reviewer executables to exercise timeouts, failed handoffs, missing tools, and packet integrity. Live model runs use the accounts configured on the machine. See the [MIT license](LICENSE).
