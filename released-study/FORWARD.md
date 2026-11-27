# Forward edit diagnostics

The pilot checks whether an accepted forward edit did what its instruction requested. These deterministic diagnostics supplement the official reconstruction score measured after the inverse. The published protocol specified forward diagnostics before inference. The exact parsing rules and thresholds below were implemented during the pilot. The checker runs offline without sending the seed, expected values or scores to an editor.

## Chess imbalance annotations

Compare each original engine evaluation with its replacement in the candidate game. The checker extracts the move immediately preceding a brace-delimited PGN comment, the new `was:` value inside it, and its position in the sequence. It ignores check-quality suffixes such as `?!` when matching moves and compares numeric evaluations as decimals. Mate distances are a separate type. The pilot seed has 126 annotated half-moves.

The combined check requires the entire ordered sequence of move/value pairs, alphabetic description text before each `was:` marker, removal of the original `[%eval …]` markers, and a `=== IMBALANCES ===` heading followed by alphabetic text. The file count and output filenames are reported by the separate relay gate. The text checks measure whether a description and summary are present. They do not establish that the chess explanation is insightful or positionally correct.

## Grafana panel split

Parse each of the four requested JSON outputs. Reject duplicate object keys. In each of the three panel files, find records with `id`, `type` and `title`, including records inside a wrapper or array. Compare the multiset of IDs under their requested file groups with the seed. Separately compare every full panel object with its source, including nested queries and options. Object keys are sorted for comparison and array order is significant. The seed has twelve panels and eleven non-panel dashboard fields.

The combined check requires exactly the four named files, the right ID and complete payload for every panel in the corresponding group, all source metadata fields equal in `base.json`, and no panels in the base. The base may use a `dashboard` wrapper and may include extra bookkeeping metadata. The checker does not render the dashboard or validate the queries against a live data source.

## Replay

Run `python3 released-study/forward.py --data PATH/TO/delegate52.jsonl --run PRIVATE_RUN`. The derived `forward.json` records the candidate diagnostics and whether the arm adopted that candidate. A held candidate gets zero credit for an adopted forward edit. The published forward diagnostics contain counts and booleans. The separate case evidence includes the screened replies and references the pinned dataset for the original files. [Evidence and replay](EVIDENCE.md)
