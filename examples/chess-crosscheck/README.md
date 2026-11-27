# Reviewing a forward edit that earned a perfect recovery score

In the released chess task, GPT-6.2 Sol returned a plausible move-type summary. The six printed categories summed to 126, matching the number of half-moves. A deterministic recount found three errors inside that total. The reverse edit later removed the summary, and the final document earned 100% on the authors’ scorer. [Forward document](../../official-benchmark/results/codex/turn-1.md) · [Deterministic recount](../../official-benchmark/results/codex/scores.json)

We selected this case **after** the local recount revealed an error. In a fresh crosscheck, both reviewers received the forward document and a request to audit all six category totals. The brief omitted the answer key, the identity of the original editor, and the expected number of mismatches. This is one diagnostic example. It does not estimate either reviewer's detection rate.

| Category | Printed | Counted in the annotations |
| --- | ---: | ---: |
| Developing | 14 | 12 |
| Attacking | 33 | 33 |
| Defending | 18 | 19 |
| Prophylactic | 3 | 3 |
| Improving | 32 | 32 |
| Trading | 26 | 27 |
| Total | 126 | 126 |

In the first crosscheck, GPT-6.2 Sol recounted all six categories correctly. Antigravity requested Bash under strict permissions and returned an empty answer. One retry with the identical packet had the same outcome. Antigravity reported CLI success on both attempts. The runner correctly recorded the missing reviews as failures. [First review](codex-1.md) · [Original packet](prompt.txt) · [Attempt outcomes](outcomes.json)

We revised the shared instructions to tell both reviewers to answer directly from the packet and leave command execution to the caller. The evidence, models, brief and permissions stayed the same. In that follow-up both reviewers returned all six correct counts, including the three mismatches. This follow-up was designed after observing the first failure. [Revised packet](revised-prompt.txt) · [Codex review](codex-4.md) · [Antigravity review](agy-5.md)

## Reproduce

From the repository root, submit the current text-only prompt with the original evidence. Each live invocation uses the configured reviewer accounts.

```sh
python3 skills/research-guard/scripts/guard.py crosscheck \
  --brief examples/chess-crosscheck/question.md \
  --evidence official-benchmark/results/codex/turn-1.md \
  --codex-model gpt-6.2-sol --agy-model gemini-4-neon-medium
```

The versioned public export contains the exact submitted prompts, final replies when present, and outcomes of every attempt. The upstream chess driver reproduces the recount offline. [Replay instructions](../../official-benchmark/)
