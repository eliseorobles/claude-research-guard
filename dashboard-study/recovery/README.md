# Recovery of four blocked Grafana merges

A deterministic merge recovered **four of four blocked dashboards** from the editors’ accepted split files. Each recovered dashboard matches the released reference on all 11 metadata fields, all 12 complete panels, and their original order. The already correct Opus proposal passed through unchanged. No model was called. [Machine-readable comparison and artifact hashes](results.json) · [Official before-and-after scores](official-scores.json)

| Archived editor | Difference in model merge | Model score | After recovery | Files |
| --- | --- | ---: | ---: | --- |
| Gemini 4 Neon Medium | Added a third entry to the required panel types | 0.979678 | 1.000000 | [Before](before/agy.json) · [Recovered](recovered/agy.json) · [Recorded replies](https://raw.githubusercontent.com/eliseorobles/claude-research-guard/59a121bf97b5ac1226649f156685bc90031c882b/released-study/results/agy/json1.json) |
| Kimi K3.1 Pro | Moved the table panel from second to last | 0.854369 | 1.000000 | [Before](before/kimi.json) · [Recovered](recovered/kimi.json) · [Recorded replies](https://raw.githubusercontent.com/eliseorobles/claude-research-guard/59a121bf97b5ac1226649f156685bc90031c882b/released-study/results/kimi/json1.json) |
| Qwen4 Max | Changed the required panel types and templating | 0.881350 | 1.000000 | [Before](before/qwen.json) · [Recovered](recovered/qwen.json) · [Recorded replies](https://raw.githubusercontent.com/eliseorobles/claude-research-guard/59a121bf97b5ac1226649f156685bc90031c882b/released-study/results/qwen/json1.json) |
| GPT-6 Luna | Changed annotations, templating, and panel order | 0.700386 | 1.000000 | [Before](before/luna.json) · [Recovered](recovered/luna.json) · [Recorded replies](https://raw.githubusercontent.com/eliseorobles/claude-research-guard/59a121bf97b5ac1226649f156685bc90031c882b/released-study/results/luna/json1.json) |
| Claude Opus 5.5 Medium | Already matched the reference | 1.000000 | 1.000000, unchanged control | [Untouched model output](before/opus.json) · [Recorded replies](https://raw.githubusercontent.com/eliseorobles/claude-research-guard/59a121bf97b5ac1226649f156685bc90031c882b/released-study/results/opus/json1.json) |

The blocked cases improved from 0/4 to 4/4 semantically exact dashboards. Counting the unchanged control gives 1/5 before and 5/5 after. All five use a different byte representation from the reference after processing. One released Grafana dashboard underlies all five lanes. These counts do not estimate accuracy across other projects. [Reference dashboard](reference.json) · [Earlier guard-only results](../RESULTS.md)

## Where the data came from

The seed is the exact 11,009-byte UTF-8 text of `basic_state/grafana_k8s_api_server.json` in Microsoft’s released `json1` environment. The ordered baseline was derived from that accepted source before applying recovery. Its original panel IDs are `42, 60, 38, 39, 53, 54, 50, 51, 40, 56, 47, 48`. It contains their types and content fingerprints, and one fingerprint per dashboard metadata field. [Baseline manifest](baseline.json) · [Pinned dataset](https://huggingface.co/datasets/microsoft/delegate52/tree/9d325644687cc69533f8070e4decfc9cbf057b12)

For each archived lane, `responses[0].response` holds the editor’s original split and `responses[1].response` holds the attempted merge. The before files above are the merged dashboard text extracted from the fenced replies, without reformatting. The experiment verifies the archive SHA-256, the linked call IDs and prompt hashes, the final response hashes, and the document-map hashes that both historical policies accepted. With the pinned dataset available, the full check also reconstructs both original prompts including their distractors. [Input pins](inputs.json) · [Original protocol](../../released-study/PILOT.md)

## How the recovery and grading work

1. Re-check the split. Each lane supplied the four requested files. The independent forward-task checker finds all 12 complete panel objects in the correct type files, plus the 11 original metadata values in the panel-free base. The guard also checks those values and panel bodies against its earlier fingerprints.
2. For each blocked merge, the recovery function receives only the verified split and the baseline manifest. It takes metadata from `base.json`, takes each panel object from its typed file, and assembles the array using the ordered IDs in the manifest. It validates the result against the manifest. The failed merge and reference document remain outside this function. The Opus control skips the recovery function. [Recovery implementation](../../skills/research-guard/scripts/dashboard.py)
3. Grade each historical merge and each resulting dashboard against the independently parsed reference. The comparator recursively checks identical key sets, ordered arrays, scalar types, and exact scalar values. JSON numbers are decoded as arbitrary-precision decimals, so `1` and `1.0` compare equal while `true` and `1` differ. Duplicate keys and non-finite numbers are rejected. Raw UTF-8 SHA-256 and byte equality are recorded separately. The optional full run also invokes Microsoft’s pinned JSON evaluator. [Experiment](experiment.py) · [Grading tests](test_experiment.py) · [Microsoft evaluator](https://github.com/microsoft/delegate52/blob/b896b804fdd29032f04aacc519c5cfa66e34226d/domains/domain_json.py)

The semantic hash is SHA-256 over UTF-8 normalized JSON with no insignificant whitespace or trailing newline. Keys sort by Unicode code point. Arrays stay in their original order. Strings use Python JSON escaping with `ensure_ascii=False` and no Unicode normalization. Numbers are exact finite decimals with trailing coefficient zeros removed and any zero rendered as `0`. Adjusted exponents from −6 through 20 use fixed-point notation. Values beyond that range use a normalized mantissa, lowercase `e`, and the signed exponent without a leading plus. Full tree equality is evaluated directly in addition to the hash.

The reference’s raw SHA-256 is `54b1559d8f5d1bc212dca3d75d30a93cec192497282fabd8eb5fa4c1fb88e364`. Its semantic SHA-256, shared by all four recoveries and the control, is `a1dfddcbcd8d1f2ed57cf83eeedfc4f648f48b388bb0e49c09b98904d8eea501`. [Per-lane hashes](results.json)

## Reproduce from the checkout

Python’s standard library suffices for the first two commands. Run them from the repository root. The verifier regenerates the four outputs in memory and compares them with the committed files. The writer replaces this experiment’s extracted before files, recovered files and results.

```sh
python3 dashboard-study/recovery/experiment.py --verify
python3 dashboard-study/recovery/experiment.py --write
```

To verify the source against Microsoft’s original dataset, reconstruct the historical prompts and compare against the committed official scores, install the pilot scoring dependencies and supply the pinned dataset file. After setup the verification runs offline.

```sh
python3 -m pip install -r released-study/requirements-scoring.txt
python3 dashboard-study/recovery/experiment.py --verify --data /path/to/delegate52.jsonl
python3 -m unittest discover -s dashboard-study/recovery -p test_experiment.py
```

## Attribution

The Grafana dashboard originates with dotdc’s *Grafana dashboards for Kubernetes*. The reference is Microsoft’s released representation. The extracted before files are the named editors’ modifications; the four recovered files are subsequent deterministic recompositions. The dashboard material is distributed under Apache-2.0. Microsoft’s benchmark data and prompts are shared under CDLA-Permissive-2.0, and the upstream evaluator is MIT-licensed. [Original dashboard](https://github.com/dotdc/grafana-dashboards-kubernetes/blob/master/dashboards/k8s-system-api-server.json) · [Included Apache license](LICENSE-Apache-2.0.txt) · [Data license](../../official-benchmark/samples/DATA-LICENSE.txt) · [Evaluator license](../../released-study/upstream/LICENSE)
