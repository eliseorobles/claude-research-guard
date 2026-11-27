# One DELEGATE-52 chess round trip

This experiment applies one published edit pair to one recorded chess game. The forward request replaces engine evaluations with move-purpose labels and a summary. The inverse request asks the model to restore the evaluations. Both requests come from the released `chess5` environment. [Microsoft dataset](https://huggingface.co/datasets/microsoft/delegate52/tree/9d325644687cc69533f8070e4decfc9cbf057b12) · [DELEGATE-52 paper](https://arxiv.org/abs/2604.15597)

Each turn uses a fresh CLI session and the upstream single-shot prompt template. The reverse turn sees only the model's forward document and the published reverse instruction. We omit distractor files. Each client gets one attempt per turn. A single pair measures recovery on this game only. It cannot establish comparative reliability over long sessions or the effect of enabling Research Guard.

The upstream chess score weights the move sequence at 70%, annotations at 10%, nine selected headers at 10%, and the game result at 10%. It tolerates some numerical differences and ignores some textual details. The separate byte-exact check covers the entire recovered file. We also count the six categories in the forward annotations and check the model's summary against its own labels. Judging each label's chess quality would require another evaluation. [Upstream evaluator at the pinned revision](https://github.com/microsoft/delegate52/blob/b896b804fdd29032f04aacc519c5cfa66e34226d/domains/domain_chess.py)

## Recorded runs, November 27, 2026

| Requested model | Upstream recovery score | Half-moves recovered | Byte-for-byte recovery | Forward category totals match |
| --- | ---: | ---: | --- | --- |
| [Gemini 4 Neon Medium](results/agy/scores.json) | 100% | 126/126 | Yes | Yes |
| [GPT-6.2 Sol](results/codex/scores.json) | 100% | 126/126 | Whitespace changed | No |
| [Claude Opus 5.5](results/claude/scores.json) | 100% | 126/126 | Yes | Yes |

All three clients recovered every half-move, and each of the four upstream component scores was 1.0. Percentages round the evaluator's floating-point sum. During the forward edit, Codex reported 14 developing moves, 18 defending moves and 26 trading moves. Its own labels contain 12, 19 and 27 respectively. That discrepancy disappears when the reverse instruction removes the summary. [Codex forward response](results/codex/turn-1.md) · [Recomputed counts](results/codex/scores.json)

## Reproduce

From this directory, install two scorer dependencies in a virtual environment. Replaying the saved responses uses no model calls.

```sh
python3 -m venv /tmp/chess-relay-env
/tmp/chess-relay-env/bin/python -m pip install -r requirements.txt
/tmp/chess-relay-env/bin/python chess_relay.py replay results/agy
/tmp/chess-relay-env/bin/python chess_relay.py replay results/codex
/tmp/chess-relay-env/bin/python chess_relay.py replay results/claude
```

To collect fresh responses, choose an unused output directory. This command makes two live calls with the selected subscription login.

```sh
/tmp/chess-relay-env/bin/python chess_relay.py run agy gemini-4-neon-medium /tmp/chess-agy-01
```

For Codex use `run codex gpt-6.2-sol`. For Claude Code use `run claude claude-opus-5-5`. Both take a fresh output directory as their last argument. Replays reconstruct the original prompts, verify SHA-256 hashes against the two raw model responses and recompute the published metrics.

## Source and licensing

- The seed is the game *am112 vs rashit49* from Lichess. Microsoft's dataset classifies the game as CC0 1.0. The included file preserves the release's text exactly. [Original game](https://lichess.org/9ir9t232) · [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)
- Philippe Laban, Tobias Schnabel, and Jennifer Neville released the benchmark data under CDLA-Permissive-2.0. The local `sample.json` contains the two selected states and their verbatim task prompts. The dataset file SHA-256 is `5618f5ab6394e1d2befde3bc8dd50e247bbc872472999eafd9f075c734b488d4`. [Pinned data release](https://huggingface.co/datasets/microsoft/delegate52/blob/9d325644687cc69533f8070e4decfc9cbf057b12/delegate52.jsonl) · [Included data license](samples/DATA-LICENSE.txt)
- Microsoft released the evaluator and prompt utilities under MIT. The chess evaluator, context utilities and prompt template are verbatim from commit `b896b804fdd29032f04aacc519c5cfa66e34226d`. The local `DomainBase` retains upstream prompt assembly and resolves files relative to this directory. The driver uses this repo's CLI adapters. [Pinned Microsoft repository](https://github.com/microsoft/delegate52/tree/b896b804fdd29032f04aacc519c5cfa66e34226d) · [Included Microsoft license](upstream/LICENSE)
