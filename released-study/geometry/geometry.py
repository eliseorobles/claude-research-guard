"""One paired annotation-geometry test and an offline, pixel-mask reference."""
import argparse
import collections
import json
from pathlib import Path
import re
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from access import edit
sys.path.insert(0, str(HERE.parents[1] / "skills/research-guard/scripts"))
from preserve import unique_keys, invalid_constant


def store(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def fixture():
    return json.loads((HERE / "fixture.json").read_bytes())


def prompt():
    return (HERE / "task.txt").read_text(encoding="utf-8") + "\n" + (HERE / "fixture.json").read_text(encoding="utf-8")


def reference(scene):
    """Transform filled pixel masks, then recover bounds from occupied pixels."""
    width, height = scene["width"] * 2 + 4, scene["height"] * 2 + 5
    objects = []
    for obj in scene["objects"]:
        x0, y0, x1, y1 = obj["box"]
        pixels = [(width - 1 - (1 + 2*x + dx), 2 + 2*y + dy)
                  for y in range(y0, y1) for x in range(x0, x1)
                  for dy in (0, 1) for dx in (0, 1)]
        xs, ys = zip(*pixels)
        objects.append({**obj, "box": [min(xs), min(ys), max(xs)+1, max(ys)+1]})
    return {"width": width, "height": height, "objects": objects}


def parse_answer(text):
    decoder = json.JSONDecoder(object_pairs_hook=unique_keys, parse_constant=invalid_constant)
    try:
        obj = decoder.decode(text.strip())
    except ValueError:
        blocks = re.findall(r"^```(?:json)?[ \t]*\r?\n(.*?)^```[ \t]*\r?$", text,
                            re.MULTILINE | re.IGNORECASE | re.DOTALL)
        if len(blocks) != 1:
            return None
        try:
            obj = decoder.decode(blocks[0].strip())
        except ValueError:
            return None
    return obj if isinstance(obj, dict) else None


def valid_box(box, width, height):
    return (isinstance(box, list) and len(box) == 4 and all(type(n) is int for n in box)
            and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)


def guard(candidate, scene):
    if not isinstance(candidate, dict):
        return ["format"]
    width, height = scene["width"] * 2 + 4, scene["height"] * 2 + 5
    if any(type(candidate.get(k)) is not int or candidate[k] != v
           for k, v in (("width", width), ("height", height))):
        return ["canvas"]
    objects = candidate.get("objects")
    if not isinstance(objects, list) or not all(isinstance(o, dict) and
        isinstance(o.get("id"), str) and isinstance(o.get("class"), str) for o in objects):
        return ["schema"]
    reasons = []
    if sorted((o["id"], o["class"]) for o in objects) != sorted((o["id"], o["class"]) for o in scene["objects"]):
        reasons.append("identity")
    if any(not valid_box(o.get("box"), width, height) for o in objects):
        reasons.append("bounds")
    return reasons


def iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    areas = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1])
    return overlap / (areas - overlap)


def score(candidate, expected):
    objects = candidate.get("objects", []) if isinstance(candidate, dict) else []
    canvas = isinstance(candidate, dict) and all(candidate.get(k) == expected[k] for k in ("width", "height"))
    indexed = collections.defaultdict(list)
    if canvas and isinstance(objects, list):
        for o in objects:
            if isinstance(o, dict) and isinstance(o.get("id"), str):
                indexed[o["id"]].append(o)
    overlap = {}
    for obj in expected["objects"]:
        matching = indexed[obj["id"]]
        box = matching[0].get("box") if len(matching) == 1 and matching[0].get("class") == obj["class"] else None
        overlap[obj["id"]] = (iou(box, obj["box"]) if valid_box(box, expected["width"], expected["height"]) else 0.0)
    exact = sum(v == 1.0 for v in overlap.values())
    return {"per_id_iou": overlap, "mean_iou": sum(overlap.values()) / len(overlap),
            "exact_boxes": exact, "complete": canvas and exact == len(overlap) and len(objects) == len(overlap)}


def evaluate(answer):
    scene = fixture()
    candidate = parse_answer(answer)
    reasons = guard(candidate, scene)
    expected = reference(scene)
    return {"guard_reasons": reasons, "unguarded": score(candidate, expected),
            "guarded": score(scene if reasons else candidate, expected), "guard_adopted": not reasons}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    run = commands.add_parser("run")
    run.add_argument("provider", choices=["go", "agy", "codex", "claude"])
    run.add_argument("model")
    run.add_argument("out", type=Path)
    check = commands.add_parser("verify")
    check.add_argument("out", type=Path)
    args = cli.parse_args()
    source = args.out / "response.md"
    saved = args.out / "scores.json"
    if args.action == "verify":
        if (args.out / "prompt.txt").read_bytes() != prompt().encode("utf-8"):
            cli.exit(1, "Archived geometry prompt differs from the registered task.\n")
        attempt = json.loads((args.out / "attempt.json").read_bytes())
        if attempt["status"] != "ok":
            cli.exit(1, "Missing successful geometry attempt.\n")
        if attempt["provider"] == "opencode-go" and (
                attempt.get("billing_source") != "go" or attempt.get("balance_cost_usd") != 0):
            cli.exit(1, "Incomplete Go billing receipt.\n")
        if json.loads(saved.read_bytes()) != evaluate(source.read_text(encoding="utf-8")):
            cli.exit(1, "Saved scores differ from replay.\n")
        return
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    (args.out / "prompt.txt").write_text(prompt(), encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        call = edit(args.provider, args.model, prompt(), Path(tmp), 180)
        fields = ("provider", "model", "reported_model", "status", "error", "billing_source", "balance_cost_usd", "duration_seconds")
        store(args.out / "attempt.json", {k: call[k] for k in fields if k in call})
        if call["status"] != "ok":
            cli.exit(1, str(call.get("error", "model call failed")) + "\n")
        source.write_bytes((Path(tmp) / "response.md").read_bytes())
    result = evaluate(source.read_text(encoding="utf-8"))
    store(saved, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
