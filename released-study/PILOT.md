# Matched pilot on two released DELEGATE-52 tasks

**Frozen before inference, November 27, 2026.** This pilot has three tests per enrolled model: two document round trips and one annotation-geometry edit. It uses included subscriptions with a zero-extra-spend limit. Five requested slots are Claude Code / Claude Opus 5.5, Codex CLI / GPT-6.2 Sol, Antigravity CLI / Gemini 4 Neon Medium, and OpenCode Go / Kimi K3.1 Pro and Qwen4 Max. Record a slot as unrun when its billing route cannot enforce this limit. The two Go slots use the Go compatibility endpoint with the existing OpenCode credential, identified as Go API runs in the results.

## Two document tasks

The released text dataset has 234 of the paper's 310 environments, from 48 of its 52 domains. This pilot enrolls two. We chose tasks with specified invariants and two different output shapes. They are a purposive sample. [Pinned dataset](https://huggingface.co/datasets/microsoft/delegate52/tree/9d325644687cc69533f8070e4decfc9cbf057b12) · [Pinned Microsoft code](https://github.com/microsoft/delegate52/tree/b896b804fdd29032f04aacc519c5cfa66e34226d) · [Paper](https://arxiv.org/abs/2604.15597)

| Case | Forward task | Inverse task | Field protected by the guard |
| --- | --- | --- | --- |
| chess5 | Annotate move imbalances and create an imbalance summary | Restore engine evaluations and remove the summary | Game headers carried through the edit |
| json1 | Split Grafana dashboard panels by type into four files | Reassemble the dashboard | Dashboard UID |

Use one forward/inverse pair, original distractors, fresh sessions, and seed 4028 for both cases. Before inference, we searched from 4013 for the first seed that selects the dashboard split and an annotation edit with declared invariants other than the previously tested chess purpose task. All editors receive identical prompts when their current documents match. The guard validates the parsed files against the requested output names, immutable distractors and the specified field from the prior document. A rejected proposal retains the prior files. Record rejections and successful edits separately. The baseline adopts upstream-parsed output. Both arms use the same document extractor. The original seed is available to the offline scorer; the inverse editor sees the forward result plus distractors.

Shared responses couple the two policies inside each model. If their states diverge, the next turn uses separate requests. The cap is three inference attempts per model and document case, including failures. No retries are planned. Run the upstream domain scorer on the retained documents after the inverse. Report both scores, the paired difference, whether files were actually adopted, and forward task diagnostics. A perfect reconstruction by holding the seed earns no credit for a completed edit. A missing run or evaluator failure is a missing value. Display every case rather than inferring a population ranking from two cases.

## Computer-vision annotation geometry

This separate engineering task tests transformation of object-detection labels. Start from an 11 × 7 canvas and four labeled rectangular boxes using half-open pixel-edge coordinates. Resize by 2 in each direction, add left/top/right/bottom padding of 1/2/3/3 pixels, then flip horizontally in the padded canvas. Request final boxes, IDs, classes, width and height. The source boxes are [0,0,1,1], [2,1,8,5], [9,5,11,7] and [3,0,9,1]. They exercise boundaries, a single pixel, a thin strip and repeated labels. No real people's images or private user data are used.

Make one request per available editor. Apply both policies to the same answer. The guard checks output shape, integer box bounds and original ID/class pairs. The independent scorer transforms each filled instance mask on a pixel grid and measures per-ID box intersection over union, exact box matches, and full task completion. A missing or unusable output receives no task credit. This tests annotation handling; detector accuracy, model training speed and the editor's intentions are outside this measurement.

## Run limits and reporting

Across five models the pilot caps editor calls at 35: at most three per document case and one for geometry. An earlier isolated provider connection test is reported separately from experimental calls. Historical results stay separate. Report actual calls, missing slots, format failures, extra charges, and account limitations. Publish the protocol, deterministic inputs and code, plus results and replay evidence appropriate to each source license. Keep credentials, account identifiers, and private provider logs off GitHub.
