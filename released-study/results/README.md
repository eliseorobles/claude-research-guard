# Fixed pilot results

Two released DELEGATE-52 environments and one synthetic annotation-geometry edit were enrolled per available model. A reviewer can replay these measurements from the recorded answers and the pinned dataset without a model login. [Protocol](../PILOT.md) · [Supplementary routes](../SUPPLEMENT.md) · [Replay instructions](../README.md)

## Document edits

Recovery compares the retained document after the inverse with the original seed using Microsoft's domain scorer. Forward checks measure specified parts of the requested change. The chess checks do not evaluate the strategic accuracy of the generated commentary. A saved response is shared between the two conditions when their input matches. Each line below represents one round trip.

| Editor and route | Task | Unprotected recovery | Guarded recovery | Forward passes (off / on) | Guard accepted | Calls |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| Gemini 4 Neon Medium · Antigravity | [chess5](agy/chess5.json) | 100.00% | 100.00% | yes / yes | 2/2 | 2 |
| Gemini 4 Neon Medium · Antigravity | [json1](agy/json1.json) | 97.97% | 97.97% | yes / yes | 2/2 | 2 |
| Kimi K3.1 Pro · OpenCode Go | [chess5](kimi/chess5.json) | 100.00% | 100.00% | yes / yes | 2/2 | 2 |
| Kimi K3.1 Pro · OpenCode Go | [json1](kimi/json1.json) | 85.44% | 85.44% | yes / yes | 2/2 | 2 |
| Qwen4 Max · OpenCode Go | [chess5](qwen/chess5.json) | 100.00% | 100.00% | yes / yes | 2/2 | 2 |
| Qwen4 Max · OpenCode Go | [json1](qwen/json1.json) | 88.14% | 88.14% | yes / yes | 2/2 | 2 |
| Claude Opus 5.5 Medium · Antigravity | [chess5](opus/chess5.json) | 100.00% | 100.00% | yes / yes | 2/2 | 2 |
| Claude Opus 5.5 Medium · Antigravity | [json1](opus/json1.json) | 100.00% | 100.00% | yes / yes | 2/2 | 2 |
| GPT-6 Luna · OpenCode Go | [chess5](luna/chess5.json) | 100.00% | 100.00% | yes / yes | 2/2 | 2 |
| GPT-6 Luna · OpenCode Go | [json1](luna/json1.json) | 70.04% | 70.04% | yes / yes | 2/2 | 2 |

The bounded document experiment made **20** editor requests. The gate held **0** proposed edits.
The case JSON includes submitted-prompt hashes, returned text, detected changes, exact-byte comparisons, and the components of each official score. [Forward diagnostic definitions](../FORWARD.md)

## Annotation geometry

Each editor transformed the same four bounding boxes. A separate pixel-mask reference computed the expected boxes. Mean IoU of 1.0 means all four boxes matched exactly.

| Editor and route | Exact boxes (off / on) | Mean IoU (off / on) | Guard accepted |
| --- | ---: | ---: | --- |
| [Gemini 4 Neon Medium · Antigravity](agy/geometry/) | 4/4 / 4/4 | 1.000 / 1.000 | yes |
| [Kimi K3.1 Pro · OpenCode Go](kimi/geometry/) | 4/4 / 4/4 | 1.000 / 1.000 | yes |
| [Qwen4 Max · OpenCode Go](qwen/geometry/) | 4/4 / 4/4 | 1.000 / 1.000 | yes |
| [Claude Opus 5.5 Medium · Antigravity](opus/geometry/) | 4/4 / 4/4 | 1.000 / 1.000 | yes |
| [GPT-6 Luna · OpenCode Go](luna/geometry/) | 4/4 / 4/4 | 1.000 / 1.000 | yes |

The geometry experiment reserved one attempt per model. It covers annotation transformations on a single fixture. Object detection on real images, training quality, throughput, and model intent require different evidence.

The native Claude Code / Opus and Codex CLI / GPT-6.2 Sol billing paths were unrun for this pilot. The Opus model was exercised via Antigravity. The OpenAI comparison used GPT-6 Luna via OpenCode Go. Earlier native CLI runs used different tasks or inputs and are reported separately. [Earlier results](../../benchmark/results/)
