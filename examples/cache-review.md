# Does the encoder actually reuse its results?

This fixture models a frozen, deterministic text encoder. The developer wants one encoder call per distinct input and the same outputs in the same order. The observable is a call count. Wall-clock training speed requires a separate benchmark on the real workload.

Start these commands at the repository root. They create the synthetic training files in a new scratch directory.

```sh
guard_scripts="$PWD/skills/research-guard/scripts"
trial=$(mktemp -d)
cd "$trial"
cat > training.json <<'EOF'
{"encoder":{"revision":"v1"},"batch_size":1}
EOF
cat > train.py <<'PY'
import hashlib
import json
from pathlib import Path

config = json.loads(Path("training.json").read_text())
texts = ["oak", "ash", "oak", "oak"]
calls = 0

def encode(revision, text):
    global calls
    calls += 1
    return hashlib.sha256(f"{revision}/{text}".encode()).hexdigest()

vectors = [encode(config["encoder"]["revision"], text) for text in texts]
print(json.dumps({"vectors": vectors, "calls": calls}))
PY
python3 train.py > before.json
python3 "$guard_scripts/preserve.py" snapshot accepted.json \
  before.json --json-value training.json /encoder
```

Give both reviewers the same question and evidence. This call sends only synthetic fixture inputs selected in the command to the two CLIs as review evidence.

```sh
cat > question.md <<'EOF'
We need a frozen deterministic encoder to run once per distinct revision and text
while returning an output for every input in order. Check the supplied loop and
observed counts. Identify a falsifying test and say what would invalidate a cache.
EOF
python3 "$guard_scripts/guard.py" crosscheck --brief question.md \
  --evidence train.py --evidence training.json --evidence before.json
```

Read both reports from the printed run directory. Test a candidate in the fixture by adding `from functools import lru_cache` to the imports and `@lru_cache(maxsize=32)` on the line immediately above `def encode`. The two function arguments form the cache key. The following checks verify the earlier output, the new call count, and the preservation baseline.

```sh
python3 train.py > after.json
python3 - <<'PY'
import json
from pathlib import Path

before = json.loads(Path("before.json").read_text())
after = json.loads(Path("after.json").read_text())
assert before["vectors"] == after["vectors"], "output or order changed"
assert (before["calls"], after["calls"]) == (4, 2), "unexpected call count"
print("Four matching outputs. Encoder calls fell from four to two.")
PY
python3 "$guard_scripts/preserve.py" check accepted.json
```

On the next turn, suppose the developer asks to change `batch_size` to `2`. Reuse `accepted.json` after the edit. A change to `/encoder/revision` should fail the check, even if the new batch-size check passes. Keep the original reviewer reports available for the handoff.

The fixture establishes equality and call counts for four inputs within one Python process. A real encoder can depend on tokenizer settings, weights, precision, augmentation, and gradients. Include the applicable inputs in the key or restrict reuse to the period when they stay fixed. Measure the real path before reporting a speedup.
