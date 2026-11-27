# Fresh dashboard experiment

This prospective study tests whether a dashboard-specific gate catches content loss during a split and subsequent merge. It uses three original, hand-authored inputs under the repository’s MIT license. The primary outcome is a completed, lossless round trip. The unit is a dashboard and model pair. Six such pairs each receive the same two gate policies.

## Frozen design

| Fixture | Contents | SHA-256 of fixture bytes |
| --- | --- | --- |
| greenhouse | A small clean control with four panels and three types | `4503b5476bba0673baa1a6769b3821dc8ce3305b4d2f15fd920fd7e3d836ccda` |
| kiln | Six panels, a state-timeline extension, ordered targets, annotations, variables and nested thresholds | `b7e8425fd504a18067aa74c4971dd01170ca13b294c8e6dad05c687d4d78735d` |
| ferry | Six panels with overrides, units, numeric-looking route strings, footer options and dashboard links | `10895d32f98f7594c109ffec88e3aefa02839fd9bd56973df735954cefea4d11` |

The case order is greenhouse, kiln, ferry for both editors. The seed identifier is 4028. There is no random fixture generation or sampling. Panel IDs are deliberately out of numeric order. Every panel has unique grid coordinates, and the original order is ascending row then column. This makes the inverse well-defined, even without an order list. Panel types can repeat nonconsecutively.

The two pinned editors are Kimi K3.1 Pro (`opencode-go/kimi-k3.1-pro`) and Qwen4 Max (`opencode-go/qwen4-max`). Both use the native OpenCode Go API with the local CLI credential. Before each request the adapter checks that Extra Usage is disabled and the subscription windows are available. It sends one text-only request with a 300-second timeout and verifies the model and a zero-balance subscription receipt. Each case has a hard ceiling of three attempts per model, including failures. The protocol has at most two reachable requests per pair and twelve for the full study. There are no retries or repair prompts. Unit tests and offline replays use no model calls.

## What the editors see

The first request provides only the current `dashboard.json` and the split instruction. The split moves top-level settings into `base.json` and puts panels into one array file per present panel type. It permits `panel_order` as a split-only list of the original IDs. Group order is immaterial. The inverse sees only the accepted split proposal and the merge instruction. It explicitly provides the grid-position sorting rule. Recovering order is therefore easier here than in the earlier dashboard benchmark. The model never receives the reference copy used by the scorer, gate diagnostics, prior conversation, or the other model’s answer. The exact instructions and encoding are in [trial.py](trial.py). One JSON object maps filenames to their parsed JSON values. The parser accepts one unambiguous JSON fence with surrounding commentary. It rejects duplicate keys and competing JSON candidates.

Both policies evaluate the same candidate on each attempted turn. The earlier gate uses the released study’s filename and dashboard-UID checker, with the single merged filename mapped to its expected name locally. The dashboard gate snapshots the starting document and checks all metadata, full panels, type membership and final global order. A failed split holds that arm and skips its inverse. If both gates accept the split, they share one identical inverse request and answer. If one accepts, it gets the inverse alone. A provider error marks the affected arm missing. A rejected or failed split earns no round-trip credit.

## Scores and limits

The independent split oracle compares metadata, the multiset of full panels in each type array, filenames, and the order list when present against the source. It compares JSON values by type and value, ignoring object-key order and whitespace. Full merge recovery requires every value and the original panel-array order. A completed lossless round trip requires an exact adopted split and an exact adopted merge. Each arm records its own adoption decisions, reasons, candidate accuracy, and missing inverse calls. A gate can correctly reject bad work while leaving a task unfinished.

The report will give attempt and completion counts, observed incorrect proposals accepted or rejected, round-trip outcomes and balance charges. Each model sees one trajectory per fixture. These purpose-built cases emphasize settings preservation and interleaved order. They cannot establish broader model rankings or a production regression rate.

## Reproduction

From a checkout, `python3 -B -m unittest discover -s dashboard-study/fresh -p 'test_*.py'` exercises the gates with controlled answers. To verify a saved trial without sending requests, run `python3 -B dashboard-study/fresh/trial.py verify kimi greenhouse PATH_TO_SAVED_TRIAL`. To start an independent live trial with your own connected subscription, substitute `run` and use a fresh output directory. The saved `trial.json` contains the exact prompts and replies, fixture and message hashes, shared call IDs, per-arm results, and billing receipts. The raw account and API diagnostics stay local.
