"""Load the pinned public text release and export a content-free coverage manifest."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath


DATA_REVISION = "9d325644687cc69533f8070e4decfc9cbf057b12"
DATA_SHA256 = "5618f5ab6394e1d2befde3bc8dd50e247bbc872472999eafd9f075c734b488d4"
CODE_REVISION = "b896b804fdd29032f04aacc519c5cfa66e34226d"
DATA_URL = f"https://huggingface.co/datasets/microsoft/delegate52/resolve/{DATA_REVISION}/delegate52.jsonl"

ENROLLED = {"chess5", "json1"}


def read_release(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATA_SHA256:
        raise ValueError("Data checksum mismatch. Supply the pinned public DELEGATE-52 JSONL file.")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(rows) != 234 or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Unexpected environment count or duplicate ID")
    return rows


def load_sample(data_path, sample_id):
    if sample_id not in ENROLLED:
        raise ValueError(f"{sample_id} is outside the two-case pilot")
    row = next((r for r in read_release(data_path) if r["sample_id"] == sample_id), None)
    if row is None:
        raise ValueError(f"Unknown sample ID: {sample_id}")
    basic = next(s for s in row["states"] if s["state_id"] == row["metadata"]["start_state"])
    seed_prefix = basic["solution_folder"] + "/"
    files = {}
    for name, content in row["files"].items():
        if not name.startswith((seed_prefix, "distractor_context/")):
            continue
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name:
            raise ValueError(f"Unexpected fixture path in {sample_id}")
        files[name] = content
    row["files"] = files
    return row


def inventory(rows):
    cases = []
    for r in sorted(rows, key=lambda r: r["sample_id"]):
        start = next(s for s in r["states"] if s["state_id"] == r["metadata"]["start_state"])
        cases.append({"id": r["sample_id"], "domain": r["sample_type"],
                      "edit_pairs": len(start["prompts"]), "enrolled": r["sample_id"] in ENROLLED})
    return {"data_revision": DATA_REVISION, "data_sha256": DATA_SHA256, "code_revision": CODE_REVISION,
            "released_environments": len(cases), "paper_environments": 310,
            "domains": dict(sorted(Counter(s["domain"] for s in cases).items())),
            "edit_pairs": sum(s["edit_pairs"] for s in cases), "samples": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    print(json.dumps(inventory(read_release(args.data)), indent=2))
