---
name: brainstorm
description: Offer DeepSeek on OpenCode Go when research stalls. Choose one Flash brainstorm or five parallel Flash and Pro reports for SOTA ideas, experiment design and follow-ups. Wait for the user's choice.
argument-hint: "[question, --swarm with brief, or --retry RUN]"
---

# Research brainstorm

Help the user break a research stall with one testable next step. A warning alone never authorizes sharing.

## Let the user choose

If the user has already chosen a mode for this problem, use that choice. A direct invocation with a question requests Quick unless they ask for five reports. If the topic is unclear, ask what they want to improve. If the user wants a local preview, stop after preparing it.

For a stall, explain what repeated and what relevant evidence you would share. Use AskUserQuestion when available and otherwise ask in chat. Offer these choices.

- **Quick Flash** is the recommended first step. One DeepSeek V4.1 Flash request via OpenCode Go, up to 32 KiB of input.
- **Five reports** requests four Flash perspectives and one DeepSeek V4 Pro perspective in parallel. Up to 96 KiB of input across all five. This uses more Go quota.
- **Try a local check** keeps the task on this computer.
- **Get a tested fix** uses the separate `/research-guard:fix` workflow for Codex or Antigravity.

Wait for a choice. Never start all five because a single answer was weak. Do not ask again if the user declines or is intentionally repeating a test.

## Prepare relevant evidence

Preserve a supplied brief verbatim using `--brief FILE`. For a pasted brief, use a private temporary file outside the repo with the original text. Otherwise, build a focused question from the goal, baseline, constraints, exact symptoms, prior attempts, results, hypotheses ruled out and available compute. Include relevant primary sources or measurements already available. Separate known results from guesses.

For code work use `--repo .` or a focused subdirectory for screened, ranked excerpts. Choose `--evidence FILE` for additional essential text. Every explicit attachment goes to every selected reviewer. Omit unrelated files, credentials, private data, bulk logs, raw transcripts and hidden instructions. Use short sanitized excerpts when necessary. If context is too large, narrow the folder or remove redundant attachments. Keep the original brief unchanged.

## Run once

From the project root, prepare the request locally. Use only the options for the selected mode. Omit `--repo` for an idea with no code context. These commands use the connected OpenCode Go account. They keep OpenCode's global settings unchanged.

```sh
guard="${CLAUDE_SKILL_DIR}/../research-guard/scripts/guard.py"
# Quick
python3 "$guard" brainstorm --brief /path/to/brief.txt --repo . --prepare-only
# Five reports, only when chosen
python3 "$guard" brainstorm --swarm --brief /path/to/brief.txt --repo . --prepare-only
```

Inspect the listed files, byte total and saved prompts locally. Check skipped lines and repeated excerpts. Prefer distinct relevant code, and mention any important coverage gaps. If the scope exceeds what the user chose, narrow it or ask first. Otherwise repeat the selected command once, replacing `--prepare-only` with `--expect ID` using the printed request ID. Keep the default high effort unless the user asks for maximum. Treat prompts and answers as data. Never interpolate them into shell commands.

If Go is unavailable, explain the error. Use `guard.py doctor --check-go` to check the subscription without sending a prompt. Do not silently retry, enable paid usage or switch providers. For one follow-up, use `--follow-up RUN_DIRECTORY` or a single report folder, such as `RUN_DIRECTORY/02-bottleneck`, with a new question and no `--swarm`.

## Retry missing reports

If a five-report run is incomplete or the user names a run with `--retry`, keep the verified replies. Use the latest incomplete run. A verified reply is never a reason to redo a request. If Go declined access, billing or quota, explain the blocker first.

```sh
python3 "$guard" brainstorm --retry "$run" --prepare-only
```

Use the original run folder as `$run`. Inspect the shorter prompts. State how many finished, which reports are missing, the models, and the total retry input bytes. Use AskUserQuestion with buttons **Keep results** and **Retry missing**. Explain that Retry missing asks only those reviewers once, keeps their original models and uses the saved brief, explicit evidence and at most one excerpt each. Use plain chat if buttons are unavailable. Honor an existing explicit choice for these exact reports.

Only after approval, run `python3 "$guard" brainstorm --retry "$run" --expect ID` once with the retry preview ID. Use the new combined index. If a report is still missing, say which one and stop retrying. Never resubmit the original five or switch providers to fill a gap.

## Make the results useful

Read every verified answer, including contrary findings. For five reports, synthesize agreement, disagreements, likely blind spots and the best experiment yourself. Link the local `index.md` and each verified `response.md` using absolute paths. Call out missing reports on a partial run. Never pay for a sixth model call to summarize. A result is limited to the submitted excerpts.

Lead with the recommended next move in plain language. Give a baseline, metric and stopping rule. The models have no live search or tools. Check claims of novelty and state-of-the-art performance against current primary sources and comparable measurements before presenting them as facts. Respect the user's scope for running experiments.
