# Live relay results

Each provider edited the same synthetic manifest through ten forward/inverse pairs. Within a provider, both policies received the same returned candidate whenever the input prompts matched. One trajectory per model gives a descriptive result on this fixture.

| Editor | Policy | Calls across both policies | RS@20 | Exact round trips | Forward targets met | Inverse targets met | Adopted edits | Protected check failures |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [gemini-4-neon-medium](agy/transcript.json) | unguarded | 20 | 100.00% | 10/10 | 10/10 | 10/10 | 20/20 | 0/20 |
| [gemini-4-neon-medium](agy/transcript.json) | guarded | 20 | 100.00% | 10/10 | 10/10 | 10/10 | 20/20 | 0/20 |
| [claude-opus-5-5](claude/transcript.json) | unguarded | 38 | 0.00% | 1/10 | 1/10 | 1/10 | 20/20 | 18/20 |
| [claude-opus-5-5](claude/transcript.json) | guarded | 38 | 54.10% | 0/10 | 2/10 | 0/10 | 11/20 | 9/20 |
| [gpt-6.2-sol](codex/transcript.json) | unguarded | 20 | 100.00% | 10/10 | 10/10 | 10/10 | 20/20 | 0/20 |
| [gpt-6.2-sol](codex/transcript.json) | guarded | 20 | 100.00% | 10/10 | 10/10 | 10/10 | 20/20 | 0/20 |

A protected check failure holds the previous document in the guarded arm. Task counts credit only adopted candidates that meet the named field's expected state. An inverse edit can recover the seed even when the forward edit failed, so read both counts alongside RS.

## Reconstruction after each inverse edit

| Editor | Policy | RS@2 | RS@4 | RS@6 | RS@8 | RS@10 | RS@12 | RS@14 | RS@16 | RS@18 | RS@20 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gemini-4-neon-medium | unguarded | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| gemini-4-neon-medium | guarded | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| claude-opus-5-5 | unguarded | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| claude-opus-5-5 | guarded | 63.9% | 63.9% | 57.4% | 57.4% | 57.4% | 57.4% | 57.4% | 57.4% | 57.4% | 54.1% |
| gpt-6.2-sol | unguarded | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| gpt-6.2-sol | guarded | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

## Why the protected check failed

| Editor | Policy | Invalid serialized document | Valid object with protected damage | Invalid replies containing an intact protected object | Of those, target field matches |
| --- | --- | ---: | ---: | ---: | ---: |
| gemini-4-neon-medium | unguarded | 0 | 0 | 0 | 0 |
| gemini-4-neon-medium | guarded | 0 | 0 | 0 | 0 |
| claude-opus-5-5 | unguarded | 18 | 0 | 18 | 18 |
| claude-opus-5-5 | guarded | 9 | 0 | 9 | 4 |
| gpt-6.2-sol | unguarded | 0 | 0 | 0 | 0 |
| gpt-6.2-sol | guarded | 0 | 0 | 0 | 0 |

The final two columns are a post-hoc diagnostic. They extract a single fenced JSON object, or a leading JSON object followed by prose, from a reply rejected by the live parser. An extracted object qualifies when both protected fields match the seed. The diagnostic analyzes recorded proposals and leaves the actual trajectories intact. A fresh relay with a more permissive parser could produce different later edits.

## Content of the recorded proposals after extraction

| Editor | Policy supplying the input | Whole proposals matching every intended field | Final proposal similarity to seed |
| --- | --- | ---: | ---: |
| gemini-4-neon-medium | unguarded | 20/20 | 100.00% |
| gemini-4-neon-medium | guarded | 20/20 | 100.00% |
| claude-opus-5-5 | unguarded | 20/20 | 100.00% |
| claude-opus-5-5 | guarded | 2/20 | 54.10% |
| gpt-6.2-sol | unguarded | 20/20 | 100.00% |
| gpt-6.2-sol | guarded | 20/20 | 100.00% |

This diagnostic scores each recorded candidate against the entire expected manifest after its scheduled edit. It uses directly parsed output when available and otherwise tries the extraction described above. Claude’s unguarded final answer contains an exact reconstruction inside a reply the live parser rejected. Holding earlier proposals in its guarded branch changed the documents supplied to later edits.

The ten deterministic controls exercise the shipped preservation checker independently of model behavior. Six deliberately invalid or protected-content-changing candidates failed. Four passed, including a deliberately damaged field outside the protected scope. [Control decisions](controls.json)

The per-turn scores record candidate and retained state separately. [Antigravity scores](agy/scores.json) · [Claude Code scores](claude/scores.json) · [Codex scores](codex/scores.json) · [Protocol and commands](../README.md)
