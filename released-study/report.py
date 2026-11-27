"""Regenerate result tables from the public paired case and geometry evidence."""
import argparse
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
LANES = {"agy": "Gemini 4 Neon Medium · Antigravity", "kimi": "Kimi K3.1 Pro · OpenCode Go",
         "qwen": "Qwen4 Max · OpenCode Go", "opus": "Claude Opus 5.5 Medium · Antigravity",
         "luna": "GPT-6 Luna · OpenCode Go"}
ARMS = ("unguarded", "guarded")
ROUTES = {
    "agy": ("agy", "gemini-4-neon-medium"),
    "opus": ("agy", "claude-opus-5-5-medium"),
    "kimi": ("opencode-go", "opencode-go/kimi-k3.1-pro"),
    "qwen": ("opencode-go", "opencode-go/qwen4-max"),
    "luna": ("opencode-go", "opencode-go/gpt-6-luna"),
}


def read(path):
    return json.loads(path.read_bytes())


def format_score(row):
    return f"{100 * row['metrics']['score']:.2f}%" if row.get("status") == "ok" else "unscored"


def generate():
    text = [
        "# Fixed pilot results",
        "",
        "Two released DELEGATE-52 environments and one synthetic annotation-geometry edit were enrolled per available model. "
        "A reviewer can replay these measurements from the recorded answers and the pinned dataset without a model login. "
        "[Protocol](../PILOT.md) · [Supplementary routes](../SUPPLEMENT.md) · [Replay instructions](../README.md)",
        "",
        "## Document edits",
        "",
        "Recovery compares the retained document after the inverse with the original seed using Microsoft's domain scorer. "
        "Forward checks measure specified parts of the requested change. The chess checks do not evaluate the strategic accuracy of the generated commentary. "
        "A saved response is shared between the two conditions when their input matches. Each line below represents one round trip.",
        "",
        "| Editor and route | Task | Unprotected recovery | Guarded recovery | Forward passes (off / on) | Guard accepted | Calls |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: |",
    ]
    counted = 0
    holds = 0
    for lane, label in LANES.items():
        for task in ("chess5", "json1"):
            e = read(RESULTS / lane / (task + ".json"))
            link = f"[{task}]({lane}/{task}.json)"
            if e["status"] != "complete":
                n = len(e["attempts"])
                counted += n
                text.append(f"| {label} | {link} | unscored | unscored | — | — | {n} |")
                continue
            m = e["public"]["metrics"]
            counted += m["request_attempts"]
            ev = {r["policy"]: r["retained"] for r in e["inverse"]["inverse_turns"]}
            checks = {r["policy"]: r for r in e["forward"]}
            passed = " / ".join("yes" if checks[a]["adopted_meeting_measured_requirements"] else "no" for a in ARMS)
            guard = m["policies"]["guarded"]
            holds += guard["turns"] - guard["adopted"]
            text.append(f"| {label} | {link} | {format_score(ev['unguarded'])} | {format_score(ev['guarded'])} | "
                        f"{passed} | {guard['adopted']}/{guard['turns']} | {m['request_attempts']} |")
    text.extend(["", f"The bounded document experiment made **{counted}** editor requests. The gate held **{holds}** proposed edits.",
                 "The case JSON includes submitted-prompt hashes, returned text, detected changes, exact-byte comparisons, "
                 "and the components of each official score. [Forward diagnostic definitions](../FORWARD.md)",
                 "", "## Annotation geometry", "",
                 "Each editor transformed the same four bounding boxes. A separate pixel-mask reference computed the expected boxes. "
                 "Mean IoU of 1.0 means all four boxes matched exactly.",
                 "", "| Editor and route | Exact boxes (off / on) | Mean IoU (off / on) | Guard accepted |",
                 "| --- | ---: | ---: | --- |"])
    for lane, label in LANES.items():
        result = RESULTS / lane / "geometry"
        call = read(result / "attempt.json")
        if (call["provider"], call["model"]) != ROUTES[lane]:
            raise ValueError(f"Geometry editor does not match lane {lane}")
        if call["provider"] == "opencode-go" and (
                call.get("reported_model") != call["model"].split("/", 1)[1]
                or call.get("billing_source") != "go" or call.get("balance_cost_usd") != 0):
            raise ValueError(f"Geometry receipt mismatch for {lane}")
        original = read(HERE / "geometry/recorded-hashes.json")[lane]
        for name, expected in original.items():
            if hashlib.sha256((result / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Geometry archive differs from captured {lane}/{name}")
        link = f"[{label}]({lane}/geometry/)"
        if call["status"] != "ok":
            text.append(f"| {link} | unscored | unscored | — |")
            continue
        scores = read(result / "scores.json")
        pairs = " / ".join(f"{scores[a]['exact_boxes']}/4" for a in ARMS)
        overlaps = " / ".join(f"{scores[a]['mean_iou']:.3f}" for a in ARMS)
        text.append(f"| {link} | {pairs} | {overlaps} | {'yes' if scores['guard_adopted'] else 'no'} |")
    text.extend(["", "The geometry experiment reserved one attempt per model. It covers annotation transformations on a single fixture. "
                 "Object detection on real images, training quality, throughput, and model intent require different evidence.",
                 "", "The native Claude Code / Opus and Codex CLI / GPT-6.2 Sol billing paths were unrun for this pilot. "
                 "The Opus model was exercised via Antigravity. The OpenAI comparison used GPT-6 Luna via OpenCode Go. "
                 "Earlier native CLI runs used different tasks or inputs and are reported separately. [Earlier results](../../benchmark/results/)", ""])
    return "\n".join(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    output = generate()
    target = RESULTS / "README.md"
    if args.check:
        if output != target.read_text(encoding="utf-8"):
            p.exit(1, "Result tables differ from public evidence.\n")
        print("Verified public result tables.")
    else:
        target.write_text(output, encoding="utf-8")
