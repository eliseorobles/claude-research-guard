# Sources and redistribution

The relay follows the single-turn, forward/inverse document-editing method of Philippe Laban, Tobias Schnabel and Jennifer Neville. It uses the released cases and the authors' domain evaluators. Our edits add a paired preservation policy and separate checks for task completion. [Paper](https://arxiv.org/abs/2604.15597) · [Pinned code](https://github.com/microsoft/delegate52/tree/b896b804fdd29032f04aacc519c5cfa66e34226d)

| Material | Source and terms |
| --- | --- |
| Public benchmark metadata, prompts and document maps | Microsoft DELEGATE-52, data revision `9d325644687cc69533f8070e4decfc9cbf057b12`, CDLA-Permissive-2.0. [Dataset](https://huggingface.co/datasets/microsoft/delegate52/tree/9d325644687cc69533f8070e4decfc9cbf057b12) · [Included license](../official-benchmark/samples/DATA-LICENSE.txt) |
| Chess, JSON and context evaluators, original prompt templates | Microsoft DELEGATE-52, code revision `b896b804fdd29032f04aacc519c5cfa66e34226d`, MIT. Files from the authors retain the original license. [License](../official-benchmark/upstream/LICENSE) |
| Chess source and edited representations | *am112 vs rashit49*, Lichess game `9ir9t232`, marked CC0 1.0 in the release. The archived answers contain model-generated changes and restorations. [Game](https://lichess.org/9ir9t232) · [CC0](https://creativecommons.org/publicdomain/zero/1.0/) |
| Grafana dashboard and edited representations | `dotdc/grafana-dashboards-kubernetes`, Kubernetes API server dashboard, Apache License 2.0. The archived answers are modified copies produced by the named models while splitting and reassembling dashboard panels. [Project](https://github.com/dotdc/grafana-dashboards-kubernetes) · [Included license](upstream/GRAFANA-LICENSE.txt) |
| Geometry annotation fixture, task, reference and measurements | Original to this repository. Rectangles and annotations are synthetic. [Project license](../LICENSE) |

The pinned JSONL file has SHA-256 `5618f5ab6394e1d2befde3bc8dd50e247bbc872472999eafd9f075c734b488d4`. Public replay reconstructs submitted prompts from that file. Stored answers do not include the CLI's diagnostic stream, account tokens, or session IDs.
