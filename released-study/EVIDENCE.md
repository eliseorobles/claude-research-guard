# Verify a published document case

A completed case file contains the declared model and route, frozen configuration, one copy of each final assistant reply, hashes, per-turn gate decisions and independent forward/inverse scores. The full input context comes from the pinned Microsoft release. Provider session metadata, private run paths and complete prompts are excluded. The Go receipt records its model, funding source and balance charge.

With the pinned dataset on disk and the dependencies from `requirements-scoring.txt` installed, run this command from the repository root. It replays all ten cases offline.

```sh
python3 released-study/evidence.py verify --data /path/to/delegate52.jsonl released-study/results/*/chess5.json released-study/results/*/json1.json
```

The verifier reconstructs each prompt using the frozen fixture, template, schedule and accepted state. It checks the input and reply SHA-256 digests, feeds the archived replies back through the gate, and recalculates all scores. It runs the two source-verified local evaluators. Model outputs are parsed as data. Official floating-point metrics are rounded to twelve decimal places because iteration order inside the upstream JSON scorer can change the last bit of a sum. File hashes, exact-match flags, counters and gate decisions are checked directly. The repository revision provides the reference for the published bytes. Offline replay checks internal consistency and cannot independently authenticate an inference provider's historical response or billing system.

To publish an authorized private checkpoint for an enrolled lane, use `evidence.py pack --data DATA --lane LANE --run PRIVATE_RUN --out CASE.json`. The packer verifies the private checkpoint, rejects named distractor blocks, distinctive twelve-token excerpts of a distractor, and selected signatures for credentials, session identifiers and local paths. It verifies the resulting package before writing it. A partial or failed run can instead report verified attempts and any prior successful replies. Such a file contains no trajectory score. The relay's `--max-calls` counts every persisted attempt for the case, including failed and interrupted requests, when a checkpoint is resumed.
