# Does the guard improve the edit?

The fixed pilot measured **zero difference between guarded and unguarded outcomes on all 15 model–task combinations**. Five models each edited a chess game, split and reassembled a Grafana dashboard, and transformed four object-detection boxes. Both policies evaluated the same proposed edit whenever their inputs matched. The guard accepted every live proposal, so the policies followed identical paths. [Paired scores and answers](results/) · [Protocol frozen before inference](PILOT.md) · [Supplementary routes](SUPPLEMENT.md)

**What the guard missed.** All five models recovered the dashboard’s twelve individual panel objects. Only Opus also recovered the entire parsed dashboard exactly. The other four changed configuration, panel order, or both. A valid dashboard UID and four correctly named files were insufficient to detect these changes. In a separate set of eight controlled edits, the gate rejected the three deliberately broken requirements it protected and accepted three deliberately corrupted values outside that scope. [Dashboard results](results/) · [Control cases](guard-controls.json)

| Round-trip dashboard result | Difference from the original |
| --- | --- |
| Opus 5.5 Medium, 100.00% | Parsed content matched. Formatting differed. |
| Gemini 4 Neon Medium, 97.97% | The dashboard dependency declaration changed. |
| Qwen4 Max, 88.14% | Dependencies and templating changed. |
| Kimi K3.1 Pro, 85.44% | The panels appeared in a different order. |
| GPT-6 Luna, 70.04% | Annotations, panel order, and templating changed. |

All five earned 100% on the official chess score. Qwen and GPT-6 Luna restored the evaluation markers but left extra descriptions in 126 move comments. Gemini and Opus recovered the entire chess file byte for byte, and Kimi changed whitespace. On the vision task all five produced the four exact boxes after extracting the JSON from their replies. This is evidence about annotation geometry on one fixture. It provides no estimate of accuracy on real images or the intent behind a model's behavior.

**Scope and cost.** This is a bounded pilot with two of the 234 released text environments. Each had one reversible pair, including the original distractors. The paper's main experiment used ten pairs per environment and included 76 additional environments unavailable in the public release. The local guard treatment checks output files, read-only distractors and a task-specific invariant; it does not invoke a second model to research each edit. There was one trajectory per editor and case. The experiment used **25 editor invocations and $0 extra**. Fifteen OpenCode Go receipts confirmed zero balance cost. The ten Antigravity invocations used the consumer CLI with additional credits disabled. A separate Kimi connection check had a zero-cost Go receipt and is excluded from experimental counts. [Public inventory](inventory.json) · [Upstream dataset](https://huggingface.co/datasets/microsoft/delegate52)

Opus and Gemini ran through Antigravity. Kimi, Qwen and GPT-6 Luna ran through the OpenCode Go API using the existing OpenCode login. The native Claude Code and Codex CLI subscription routes were held because their zero-overage settings could not be verified. The supplement records the model and harness substitutions before their experimental calls. The earlier native CLI experiments have separate results. [Routing record](SUPPLEMENT.md) · [Earlier native runs](../benchmark/results/)

The published pilot used the original UID check. Historical evidence and checkpoints replay with their recorded policy. New `relay.py run` invocations on the Grafana split/merge default to `split-merge-v3`. After a rejected merge, the guard can restore the dashboard from the prior verified split. The trace records the rejected model candidate separately from the locally recovered result. A rejected split stays on hold. To repeat earlier conditions, use `--dashboard-guard uid-only` or `--dashboard-guard split-merge-v2`. [Detection experiment](../dashboard-study/) · [Recovery evidence](../dashboard-study/recovery/)

## Replay from a checkout

The following commands need Python 3.11, two domain scorers and the pinned dataset. They download Microsoft's public inputs once. After that, verification runs offline without any model accounts.

```sh
python3 -m venv /tmp/delegate-pilot-env
/tmp/delegate-pilot-env/bin/python -m pip install -r released-study/requirements-scoring.txt
curl -fL --retry 2 -o /tmp/delegate52.jsonl \
  https://huggingface.co/datasets/microsoft/delegate52/resolve/9d325644687cc69533f8070e4decfc9cbf057b12/delegate52.jsonl
/tmp/delegate-pilot-env/bin/python released-study/evidence.py verify \
  --data /tmp/delegate52.jsonl released-study/results/*/chess5.json released-study/results/*/json1.json
for lane in agy kimi qwen opus luna; do
  /tmp/delegate-pilot-env/bin/python released-study/geometry/geometry.py verify "released-study/results/$lane/geometry"
done
/tmp/delegate-pilot-env/bin/python released-study/control_guard.py
/tmp/delegate-pilot-env/bin/python released-study/report.py --check
```

The verifier checks the dataset SHA-256, reconstructs each prompt, checks the answer hashes, and recomputes both policies' outcomes with the authors' domain scorers. The offline forward diagnostics check specified properties of the intermediate edits, including the full panel contents. The geometry verifier independently transforms filled pixel masks. [Evidence format](EVIDENCE.md) · [Forward checks and limits](FORWARD.md) · [Source attribution and licenses](SOURCES.md)
