# Dashboard guard results

The saved set contains the five original model trajectories on one released dashboard. The fresh set contains three new dashboards edited by both Kimi K3.1 Pro and Qwen4 Max. The old and new guards judge the same reply when they see the same inputs. These are paired decisions on the available proposals. Each dashboard–model combination was run once.

| Outcome | Saved · original | Saved · new | Fresh · original | Fresh · new |
| --- | ---: | ---: | ---: | ---: |
| Valid proposals accepted | 6 | 6 | 12 | 12 |
| Valid proposals held | 0 | 0 | 0 | 0 |
| Defective proposals accepted | 4 | 0 | 0 | 0 |
| Defective proposals held | 0 | 4 | 0 | 0 |
| Exact round trips delivered | 1/5 | 1/5 | 6/6 | 6/6 |

Accepting a valid split and accepting an exact merge are separate decisions. A blocked merge leaves its valid split available for correction. A withheld or unobserved inverse earns no completed round-trip credit. [Saved per-proposal audit](results/saved.json)

## Fresh cases

| Fixture and full transcript | Editor | Original guard | New guard |
| --- | --- | --- |
| [greenhouse](fresh/results/kimi/greenhouse/trial.json) | Kimi | exact round trip | exact round trip |
| [kiln](fresh/results/kimi/kiln/trial.json) | Kimi | exact round trip | exact round trip |
| [ferry](fresh/results/kimi/ferry/trial.json) | Kimi | exact round trip | exact round trip |
| [greenhouse](fresh/results/qwen/greenhouse/trial.json) | Qwen | exact round trip | exact round trip |
| [kiln](fresh/results/qwen/kiln/trial.json) | Qwen | exact round trip | exact round trip |
| [ferry](fresh/results/qwen/ferry/trial.json) | Qwen | exact round trip | exact round trip |

The fresh run used 12 editor calls, 12 of which returned verified Go subscription receipts. Total balance charges were $0.00. The saved replay used no model calls. Fresh merge instructions included a way to recover the order from the grid when a split omitted the order list. This makes the fresh task easier to invert than the historical one. [Protocol and fixtures](fresh/) · [Guard and reproduction instructions](README.md)

## Supplemental injected faults

The original guard caught 0/6 deliberately altered merges. The new guard caught 6/6. Both accepted all three clean controls. One nested setting and one global panel order were changed independently on each new fixture. These deliberate faults are reported separately from the live cases. [Changed values, permutations and decisions](results/fault-controls.json)
