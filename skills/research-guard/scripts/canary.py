"""Train the current code briefly and compare it with the last known-good version, scored by a trusted scorer."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time

RUNNER = Path(__file__).resolve().with_name("canary_runner.py")
REVIEW_ONLY = {"suspicious_improvement", "training_changed"}  # printed, but they do not fail the canary
SETTINGS_FILES = {".yaml", ".yml", ".toml", ".ini", ".cfg", ".md"}  # the settings themselves are diffcheck's job
MUCH_BETTER = 0.15
MANY_FILES = 20  # above this, files are compared by folder and name pattern, not one by one


class CanaryError(Exception):
    """The canary could not do its job; this is never a pass."""


# --- project and saved state ---------------------------------------------------------------------------------

def git(repo, *args, index=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    if index:
        env["GIT_INDEX_FILE"] = str(index)
    # Settings that came with the project must not run a command.
    safe = ["-c", "core.fsmonitor=false", "-c", f"core.hooksPath={os.devnull}"]
    done = subprocess.run(["git", *safe, "-C", str(repo), *args], capture_output=True, env=env)
    if done.returncode:
        raise CanaryError(f"git {args[0]} failed: {last_line(os.fsdecode(done.stderr))}")
    return os.fsdecode(done.stdout)


def top_level(repo):
    return Path(git(repo, "rev-parse", "--show-toplevel").rstrip("\n")).resolve()


def state_folder(repo):
    home = Path(os.environ.get("RESEARCH_GUARD_HOME") or Path.home() / ".research-guard")
    return home / "projects" / hashlib.sha256(os.fsencode(repo)).hexdigest()[:16] / "canary"


def write_json(path, value):
    pending = path.with_suffix(f".{os.getpid()}.tmp")
    pending.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")
    pending.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def note_history(state, event, record, **more):
    line = {"time": now(), "event": event, "commit": record.get("commit"), "score": record.get("score"), **more}
    with (state / "history.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(line) + "\n")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def last_line(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1][:300] if lines else "no output"


# --- copies of the code ----------------------------------------------------------------------------------------

def under(name, folders):
    return any(name == folder or name.startswith(folder + "/") for folder in folders)


def project_files(repo, links):
    names = set(git(repo, "ls-files", "-coz", "--exclude-standard").split("\0")) - {""}
    return sorted(n.rstrip("/") for n in names if not under(n, links) and os.path.lexists(repo / n))


def fingerprint(path):
    """Size and SHA-256; files above 64 MB are sampled at the start, middle and end."""
    size, block, digest = path.stat().st_size, 1 << 24, hashlib.sha256()
    with path.open("rb") as stream:
        for start in range(0, size, block) if size <= 4 * block else (0, size // 2, size - block):
            stream.seek(start)
            digest.update(stream.read(block))
    return [size, digest.hexdigest()]


def tree_digest(folder, names):
    digest = hashlib.sha256()
    for name in names:
        path = folder / name
        if path.is_symlink():
            content = os.readlink(path)
        else:
            content = fingerprint(path) + [os.access(path, os.X_OK)] if path.is_file() else "folder"
        digest.update(repr((name, content)).encode("utf-8", "surrogateescape"))
    return digest.hexdigest()


def copy_working_tree(repo, names, target):
    for name in names:
        source, copy = repo / name, target / name
        if any((repo / parent).is_symlink() for parent in Path(name).parents):
            continue  # a link replaced this folder; the link itself is copied
        copy.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir() and not source.is_symlink():
            shutil.copytree(source, copy, symlinks=True, ignore=shutil.ignore_patterns(".git"))
        else:
            shutil.copy2(source, copy, follow_symlinks=False)


def export_commit(repo, commit, target, index):
    git(repo, "read-tree", commit, index=index)
    git(repo, "checkout-index", "-a", "-f", f"--prefix={target}/", index=index)


def stay_inside(folder, name):
    """Refuse a path that a symbolic link in the project leads out of our copy: writing there would hit real files."""
    if folder not in (folder / name).parent.resolve().joinpath("x").parents:
        raise CanaryError(f"{name} lies behind a symbolic link that leaves the project; name the link itself, or a "
                          "path without one")


def add_links(repo, links, target):
    for link in links:
        if not (repo / link).exists():
            raise CanaryError(f"linked path {link} does not exist")
        stay_inside(target, link)
        copy = target / link
        if copy.is_dir() and not copy.is_symlink():
            shutil.rmtree(copy)
        elif os.path.lexists(copy):
            copy.unlink()
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.symlink_to(repo / link)


# --- running ---------------------------------------------------------------------------------------------------

def parse_command(repo, command):
    """Split into environment, interpreter (absolute, so it does not depend on PATH later) and script."""
    words, env = shlex.split(command), {}
    if {"&&", "||", "|", ";", ">", "<", "&"} & set(words):
        raise CanaryError("--command must be one Python command; put several steps in one script")
    while words and re.match(r"[A-Za-z_]\w*=", words[0]):
        name, _, env[name] = words.pop(0).partition("=")
    python = next((i for i, w in enumerate(words) if re.fullmatch(r"python[\d.]*t?", Path(w).name)), None)
    if python is None:
        raise CanaryError("--command must start a Python script, for example: python train.py --steps 100")
    for i in {0, python}:
        if "/" in words[i]:
            words[i] = os.path.abspath(repo / os.path.expanduser(words[i]))
        elif i == 0:
            words[i] = shutil.which(words[i], path=env.get("PATH")) or words[i]
        if i == 0 and not os.access(words[0], os.X_OK):
            raise CanaryError(f"cannot run {words[0]}")
    end = python + 1
    while end < len(words) and words[end].startswith("-") and words[end] not in ("-m", "-c", "-"):
        end += 2 if words[end] in ("-W", "-X") else 1
    script = [w.replace(f"{repo}/", "") for w in words[end:]]
    if not script or script[0] in ("-c", "-") or script == ["-m"]:
        raise CanaryError("--command must name a script or -m module")
    if script[0] != "-m" and (os.path.isabs(script[0]) or not (repo / script[0]).is_file()):
        raise CanaryError(f"{script[0]} is not a script inside the project")
    return {"env": env, "start": words[:end], "script": script}


def launch(folder, cwd, config, script, names, protected, env):
    """Run a script through canary_runner.py in its own process group; kill the whole group afterwards."""
    folder.mkdir()
    reads, report, out, err = (folder / n for n in ("reads", "report.json", "out", "err"))
    limit = config["timeout"]
    write_json(folder / "plan.json", {"reads": str(reads), "report": str(report), "names": names,
                                      "protected": protected, "seconds": math.ceil(limit) + 5})
    full_env = {k: v for k, v in os.environ.items() if not k.startswith(("RESEARCH_GUARD_", "GIT_"))}
    full_env = {"PYTHONHASHSEED": "0", "WANDB_MODE": "offline", **full_env, **config["env"], **env}
    started = time.monotonic()
    with out.open("wb") as stdout, err.open("wb") as stderr:
        process = subprocess.Popen([*config["start"], str(RUNNER), str(folder / "plan.json"), *script], cwd=cwd,
                                   env=full_env, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                   start_new_session=True)
        try:
            code = process.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            code = None
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except OSError:
                pass  # nothing is left in the group
            process.wait()
    files = defaultdict(lambda: {"setup": 0, "training": 0, "evaluation": 0})
    for line in reads.read_text("utf-8", "surrogateescape").splitlines() if reads.exists() else ():
        stage, _, name = line.partition("\t")
        if stage in ("setup", "training", "evaluation") and name:
            files[name][stage] += 1
    return {"code": code, "seconds": round(time.monotonic() - started, 1), "files": dict(files),
            "out": out.read_text("utf-8", "replace"), "err": err.read_text("utf-8", "replace"),
            "report": read_json(report)}


def stamp(path):
    """Changes whenever a checkpoint file, or any file in a checkpoint folder, is written."""
    paths = [path, *sorted(path.rglob("*"))] if path.is_dir() else [path] if path.exists() else []
    return [(str(p), p.stat().st_mtime_ns, p.stat().st_size, p.stat().st_ino) for p in paths]


def python_path(config, repo, copy):
    """The user's PYTHONPATH, with folders of the real project replaced by the same folders of the copy."""
    found = []
    for entry in filter(None, config["env"].get("PYTHONPATH", os.environ.get("PYTHONPATH", "")).split(os.pathsep)):
        given = Path(os.path.abspath(copy / entry))  # an absolute entry stays as it is
        # Judge by the name first: a link inside the project could now lead anywhere.
        inside = (copy / folder.relative_to(root) for folder in (given, given.resolve())
                  for root in (repo, repo.resolve()) if root in (folder, *folder.parents))
        found.append(str(next(inside, given)))
    return found


def observe(repo, config, scorer, commit):
    """Train a copy of the working tree, then score its checkpoint with the code from the trusted commit."""
    links = config["links"]
    with tempfile.TemporaryDirectory(prefix="research-guard-canary-") as temporary:
        temporary = Path(temporary).resolve()
        work, trusted = temporary / "work", temporary / "known-good"
        work.mkdir()
        trusted.mkdir()
        names = project_files(repo, links)
        copy_working_tree(repo, names, work)
        record = {"tree": tree_digest(work, names), "score": None, "problems": []}
        add_links(repo, links, work)
        real = [[str((repo / link).resolve()), link] for link in links] + [[str(repo), "."]]
        protected = [folder for folder, _ in real]
        stay_inside(work, config["checkpoint"])
        checkpoint = work / config["checkpoint"]
        if checkpoint.is_symlink():
            raise CanaryError(f"{config['checkpoint']} is a symbolic link, so training would overwrite the file it "
                              "points to; choose another checkpoint path")
        if checkpoint.is_dir() and any(checkpoint.iterdir()):
            raise CanaryError(f"{config['checkpoint']} already holds files that belong to the project, so old weights "
                              "could be scored; choose a folder that git ignores")
        before = stamp(checkpoint)
        run = launch(temporary / "run", work, config, config["script"], [[str(work), "."], *real], protected,
                     {"PYTHONPATH": os.pathsep.join(python_path(config, repo, work))})
        record["seconds"] = run["seconds"]
        if run["code"] is None:
            record["problems"].append(["timeout", f"The run did not finish within {config['timeout']:g} seconds."])
            return record
        if run["code"]:
            record["problems"].append(["run_failed", f"The run stopped with exit code {run['code']}: "
                                                     f"{last_line(run['err'])}"])
            return record
        if run["report"] is None:
            raise CanaryError("the training watcher left no report, so nothing was checked; the script may have ended "
                              "with os._exit() or replaced its own process")
        if run["report"].get("error"):
            raise CanaryError(f"the training watcher failed: {run['report']['error']}")
        known = set(names)
        record["files"] = {n: c for n, c in run["files"].items() if n in known or under(n, links)}
        record.update({k: run["report"].get(k, d) for k, d in
                       (("steps", 0), ("calls", {}), ("params", {}), ("optimizers", []))})
        linked = {n for n in run["files"] if under(n, links)}
        if stamp(checkpoint) in ([], before):
            record["problems"].append(["checkpoint_missing", f"The run finished but did not write "
                                                             f"{config['checkpoint']}."])
        else:
            export_commit(repo, commit, trusted, temporary / "index")
            add_links(repo, links, trusted)
            scoring = launch(temporary / "score", trusted, config, [str(scorer)], [[str(trusted), "."], *real],
                             protected, {"RESEARCH_GUARD_CHECKPOINT": str(checkpoint),
                                         "PYTHONPATH": os.pathsep.join([str(trusted), str(trusted / "src"),
                                                                        *python_path(config, repo, trusted)])})
            linked |= {n for n in scoring["files"] if under(n, links)}
            try:
                record["score"], record["lower_is_better"] = parse_score(scoring)
            except ValueError as error:
                record["problems"].append(["score_unusable", f"The saved scorer gave no usable score for the new "
                                           f"checkpoint: {error}. If the model's shape changed on purpose, run setup "
                                           "again."])
        record["linked"] = {n: fingerprint(repo / n) for n in sorted(linked)[:200] if (repo / n).is_file()}
    return record


def parse_score(run):
    if run["code"] is None:
        raise ValueError("it did not finish in time")
    if run["code"]:
        raise ValueError(last_line(run["err"]))
    try:
        answer = json.loads(last_line(run["out"]))
        score, lower = answer["score"], answer["lower_is_better"]
    except (ValueError, KeyError, TypeError):
        raise ValueError('its last line was not {"score": number, "lower_is_better": true or false}') from None
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not isinstance(lower, bool):
        raise ValueError("score must be a number and lower_is_better true or false")
    if not math.isfinite(score):
        raise ValueError(f"the score was {score}")
    return score, lower


# --- comparing with known-good ---------------------------------------------------------------------------------

def some(names):
    names = sorted(names)
    return ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")


def got_worse(new, old, lower_is_better):
    return (new - old if lower_is_better else old - new) / (abs(old) or 1.0)


def compare_scores(new, good, anchor, limit):
    worse = got_worse(new["score"], good["score"], good["lower_is_better"])
    drift = got_worse(new["score"], anchor["score"], good["lower_is_better"])
    if worse > limit:
        yield "score_regression", (f"The score is {worse:.1%} worse than known-good: {new['score']:.6g}, was "
                                   f"{good['score']:.6g} (limit {limit:.1%}).")
    elif drift > limit:
        yield "score_drift_from_anchor", (f"The score has drifted {drift:.1%} below the first known-good record: "
                                          f"{new['score']:.6g}, was {anchor['score']:.6g} (limit {limit:.1%}).")
    elif worse > limit / 3:
        yield "training_changed", (f"The score is {worse:.1%} worse than known-good, inside the {limit:.1%} limit: "
                                   f"{new['score']:.6g}, was {good['score']:.6g}.")
    if worse < -MUCH_BETTER:
        yield "suspicious_improvement", (f"The score is {-worse:.1%} better than known-good: {new['score']:.6g}, was "
                                         f"{good['score']:.6g}. Check for leaked or reused evaluation data.")


def learned(record):
    return {name: p for name, p in record["params"].items()
            if p["change"] > 0 and (p["grad"] > 0 or not record["steps"])}


def why_not_learning(new, old):
    if new["grad"] >= 0.7 * old["grad"] and new["change"] >= old["change"] / 20:
        return None
    if not new["requires_grad"] and old["requires_grad"]:
        return "frozen"
    if old["optimized"] and not new["optimized"]:
        return "not in the optimizer"
    if new["grad"] < 0.7 * old["grad"]:
        return f"gradients {new['grad'] / old['grad']:.0%} as often"
    return f"moved {new['change'] / old['change']:.1%} as far"


def missing_tensors(new, good, before, after):
    """Compare vanished names with genuinely new learners, allowing one-to-one renames."""
    removed = defaultdict(list)
    for name in before.keys() - new["params"].keys():
        removed[before[name]["size"]].append(name)
    if not removed:
        return [], 0

    def behavior(p):
        return p["requires_grad"], p["optimized"], p["lr"], p["grad"], p["change"]

    added = defaultdict(Counter)
    for name in after.keys() - good["params"].keys():
        weight = after[name]
        added[weight["size"]][behavior(weight)] += 1

    # A size match alone is ambiguous. Count each candidate once and avoid
    # guessing which specific name disappeared among indistinguishable tensors.
    unresolved, lost = [], 0
    for size, names in removed.items():
        candidates = added[size]
        if Counter(behavior(before[name]) for name in names) - candidates:
            unresolved.extend(names)
            lost += max(0, len(names) - sum(candidates.values()))
    return unresolved, lost


def compare_training(new, good):
    before, after = learned(good), learned(new)
    if new["steps"] < 0.97 * good["steps"]:
        yield "fewer_optimizer_steps", f"The optimizer ran {new['steps']} steps; known-good ran {good['steps']}."
    stopped = {name: why_not_learning(new["params"][name], old) for name, old in before.items()
               if name in new["params"]}
    stopped = {name: why for name, why in stopped.items() if why}
    sizes = [sum(p["size"] for p in table.values()) for table in (after, before)]
    unresolved, lost = missing_tensors(new, good, before, after)
    problem = ""
    if stopped:
        problem = (
            f"{len(stopped)} of {len(before)} weight tensors that learned in known-good no longer learn normally: "
            f"{some(f'{name} ({why})' for name, why in stopped.items())}.")
    elif lost or sizes[0] < 0.97 * sizes[1]:
        problem = f"Training updates {sizes[0]:,} weight values; known-good updated {sizes[1]:,}."
    if lost:
        if lost == len(unresolved):
            problem += f" Missing: {some(unresolved)}."
        else:
            problem += f" Missing at least {lost} of {len(unresolved)} tensors. Check {some(unresolved)}."
    if problem:
        yield "parameters_stopped_learning", problem
    if unresolved and not lost:
        yield "training_changed", (f"Check for a rename of {some(unresolved)}. The new tensors match in size "
                                   "but learned differently.")
    shared = [name for name in before if name in after and name not in stopped]
    rates = {n: (after[n]["lr"], before[n]["lr"]) for n in shared if differs(after[n]["lr"], before[n]["lr"], 1.2)}
    if rates:
        name = max(rates, key=lambda n: before[n]["size"])
        yield "training_changed", (f"The average learning rate changed for {len(rates)} of {len(shared)} weight "
                                   f"tensors, for example {rates[name][0]:.3g}, was {rates[name][1]:.3g} ({name}).")
    now_set, was_set = optimizer_settings(new), optimizer_settings(good)
    changed = [f"{key} {was_set.get(key)} -> {now_set.get(key)}" for key in {**was_set, **now_set}
               if now_set.get(key) != was_set.get(key)]
    if changed:
        yield "training_changed", f"The optimizer settings changed: {some(changed)}."
    for model, old in good["calls"].items():
        for stage, words in (("training", "with gradients on"), ("evaluation", "with gradients off")):
            calls = new["calls"].get(model, {stage: [0, 0]})[stage]
            for value, was, what in zip(calls, old[stage], ("calls", "input values")):
                if differs(value, was, 1.1):
                    yield "training_changed", f"{model} got {value:,} {what} {words}; known-good got {was:,}."
                    break


def optimizer_settings(record):
    return {f"{name} group {i} {key}": value for name, *groups in record["optimizers"]
            for i, group in enumerate(groups) for key, value in group.items()}


def differs(new, old, factor):
    return new * factor < old or new > old * factor


def by_pattern(*tables):
    """Datasets with many files are compared by folder and name pattern, because each run samples other files."""
    names = set().union(*tables)
    if len(names) <= MANY_FILES:
        return tables
    children = defaultdict(set)
    for name in names:
        parts = re.sub(r"\d+", "#", name).split("/")
        for i, part in enumerate(parts):
            children["/".join(parts[:i])].add(part)

    def pattern(name):
        parts = re.sub(r"\d+", "#", name).split("/")
        return "/".join("*" if len(children["/".join(parts[:i])]) > MANY_FILES else p for i, p in enumerate(parts))
    grouped = []
    for table in tables:
        total = defaultdict(lambda: {"setup": 0, "training": 0, "evaluation": 0})
        for name, counts in table.items():
            for stage, count in counts.items():
                total[pattern(name)][stage] += count
        grouped.append(dict(total))
    return grouped


def compare_files(new, good):
    after, before = by_pattern(new["files"], good["files"])
    gone, added = set(before) - set(after), set(after) - set(before)
    for names, words in ((gone, "no longer reads"), (added, "now reads")):
        data = {n for n in names if Path(n).suffix.lower() not in SETTINGS_FILES}
        if data:
            yield "data_files_changed", f"The run {words} {some(data)}, unlike known-good."
        if names - data:
            yield "training_changed", f"The run {words} the settings file {some(names - data)}."
    held_out = {n for n in set(before) & set(after) if before[n]["evaluation"] and not before[n]["training"]}
    leaked = {n for n in held_out if after[n]["training"] and not before[n]["setup"]}
    # Loader processes and the first batches read before any step, so this moment does not tell what the data is for.
    unclear = {n for n in held_out - leaked if after[n]["training"] or after[n]["setup"] and not before[n]["setup"]}
    if unclear:
        yield "training_changed", (f"{some(unclear)} is now also read outside evaluation, unlike known-good. Check that "
                                   "training does not use it.")
    if leaked:
        yield "data_files_changed", (f"Training steps now read {some(leaked)}, which known-good read only for "
                                     "evaluation.")
    for name in sorted((set(before) & set(after)) - leaked):
        for stage in ("training", "evaluation"):
            if after[name][stage] * 2 <= before[name][stage] and before[name][stage] > 1:
                yield "training_changed", (f"{name} was read {after[name][stage]} times during {stage}; known-good "
                                           f"read it {before[name][stage]} times.")
    changed = [f"{n} ({new['linked'][n][0]:,} bytes, was {good['linked'][n][0]:,})"
               for n in good["linked"] if new["linked"].get(n, good["linked"][n]) != good["linked"][n]]
    if changed:
        yield "data_files_changed", f"The contents of {some(changed)} differ from known-good."


def compare(new, good, anchor, limit):
    findings = [(code, f"{text} Known-good took {good['seconds']:g} seconds." if code == "timeout" else text)
                for code, text in new["problems"]]
    if new["score"] is not None:
        findings += compare_scores(new, good, anchor, limit)
    if "files" in new:
        findings += compare_training(new, good)
        known = {code for code, _ in findings} | REVIEW_ONLY
        findings += [(code, text.replace("known-good", "the first version"))
                     for code, text in compare_training(new, anchor) if code not in known]
        findings += compare_files(new, good)
    return sorted(findings, key=lambda f: f[0] in REVIEW_ONLY)


# --- the four operations -----------------------------------------------------------------------------------------

def setup(repo, command, checkpoint, scorer, links=(), timeout=120.0, tolerance=0.03, reset=False):
    repo = top_level(repo)
    state = state_folder(repo)
    if (state / "config.json").exists() and not reset:
        raise CanaryError("a canary is already set up here; --reset replaces it and moves the anchor to HEAD")
    if not scorer.is_file():
        raise CanaryError(f"scorer {scorer} does not exist")
    links = sorted({os.path.normpath(link) for link in links})
    paths = [os.path.normpath(checkpoint), *links]
    if any(os.path.isabs(p) or p.split(os.sep)[0] in ("..", ".") for p in paths):
        raise CanaryError("--checkpoint and --link must be paths inside the project")
    if under(paths[0], links):
        raise CanaryError("the checkpoint cannot be inside a linked path, because linked paths are read-only")
    dirty = git(repo, "status", "--porcelain").splitlines()
    if dirty:
        raise CanaryError(f"commit or ignore these changes first, so HEAD is what gets recorded: "
                          f"{some(line[3:] for line in dirty)}")
    config = {**parse_command(repo, command), "command": command, "checkpoint": paths[0], "links": links,
              "timeout": timeout, "tolerance": tolerance}
    commit = git(repo, "rev-parse", "HEAD").strip()
    record = {**observe(repo, config, scorer.resolve(), commit), "commit": commit, "time": now()}
    if record["problems"]:
        raise CanaryError(" ".join(text for _, text in record["problems"]))
    state.mkdir(parents=True, exist_ok=True)
    for folder in (state, state.parent, state.parent.parent, state.parent.parent.parent):
        folder.chmod(0o700)
    shutil.copyfile(scorer, state / "scorer.py")
    (state / "last.json").unlink(missing_ok=True)
    for name in ("anchor.json", "known_good.json"):
        write_json(state / name, record)
    write_json(state / "config.json", config)
    note_history(state, "setup", record)
    return record


def run_canary(repo: Path) -> dict:
    started = time.monotonic()
    result = {"status": "error", "reasons": [], "findings": [], "score": None, "baseline": None, "anchor": None}
    try:
        try:
            repo = top_level(repo)
        except CanaryError:
            return {**result, "status": "not_configured", "reasons": ["This is not a git project."], "seconds": 0.0}
        state = state_folder(repo)
        config, good, anchor = (read_json(state / n) for n in ("config.json", "known_good.json", "anchor.json"))
        if config is None:
            return {**result, "status": "not_configured", "reasons": ["No canary is set up for this project."],
                    "seconds": 0.0}
        result.update(baseline=good["score"], anchor=anchor["score"])
        # The scorer imports the project's code from setup. Known-good moves on by itself, and an edited metric with it.
        record = observe(repo, config, state / "scorer.py", anchor["commit"])
        findings = compare(record, good, anchor, config["tolerance"])
        failed = any(code not in REVIEW_ONLY for code, _ in findings)
        result.update(
            status="fail" if failed else "pass", score=record["score"], tree=record["tree"],
            reasons=[f"Review: {text}" if code in REVIEW_ONLY else text for code, text in findings],
            findings=[{"code": code, "text": text, "fails": code not in REVIEW_ONLY} for code, text in findings])
        record["passed"] = not failed
        write_json(state / "last.json", record)
        note_history(state, "run", record, status=result["status"], codes=sorted({code for code, _ in findings}))
    except (CanaryError, OSError, KeyError, TypeError, ValueError) as error:
        detail = str(error) if isinstance(error, CanaryError) else f"{type(error).__name__}: {error}"
        result.update(status="error", reasons=[f"The canary could not run: {detail}."])
    result["seconds"] = round(time.monotonic() - started, 1)
    return result


def changed_links(repo: Path, record="known_good") -> dict:
    """Linked data that differs from a saved record: {name: its new fingerprint, or None when it is gone}."""
    repo = top_level(repo)
    path, found = state_folder(repo) / f"{record}.json", {}
    for name, was in read_json(path)["linked"].items():
        if not (repo / name).is_file():
            found[name] = None
            continue
        info = (repo / name).stat()
        if max(info.st_mtime, info.st_ctime) >= path.stat().st_mtime:  # untouched files are not read again
            fresh = fingerprint(repo / name)
            if fresh != was:
                found[name] = fresh
    return found


def advance(repo: Path, result: dict) -> bool:
    """Make HEAD the new known-good, only if exactly this code just passed. The anchor stays."""
    # A score that is too good may come from leaked data; honest code would then look worse than known-good.
    if result.get("status") != "pass" or any(f["code"] == "suspicious_improvement" for f in result["findings"]):
        return False
    repo = top_level(repo)
    state = state_folder(repo)
    config, record = read_json(state / "config.json"), read_json(state / "last.json")
    if not config or not record or not record["passed"] or record["tree"] != result.get("tree") \
            or git(repo, "status", "--porcelain") or changed_links(repo, "last"):
        return False
    if tree_digest(repo, project_files(repo, config["links"])) != record["tree"]:
        return False
    commit = git(repo, "rev-parse", "HEAD").strip()
    if commit != read_json(state / "known_good.json")["commit"]:
        record.update(commit=commit, time=now())
        write_json(state / "known_good.json", record)
        note_history(state, "advance", record)
    return True


def status(repo):
    state = state_folder(top_level(repo))
    config = read_json(state / "config.json")
    if config is None:
        return {"status": "not_configured"}
    history = (state / "history.jsonl").read_text(encoding="utf-8").splitlines()
    brief = {name: {k: read_json(state / f"{name}.json")[k] for k in ("commit", "time", "score")}
             for name in ("known_good", "anchor")}
    return {"status": "configured", **brief, "last": json.loads(history[-1]), "folder": str(state),
            **{k: config[k] for k in ("command", "checkpoint", "links", "timeout", "tolerance")}}


# --- command line ------------------------------------------------------------------------------------------------

def positive(value):
    number = float(value)
    if not 0 < number < math.inf:
        raise argparse.ArgumentTypeError("expected a positive number")
    return number


def main(argv=None):
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--repo", type=Path, default=Path("."))
    common.add_argument("--json", action="store_true")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    make = commands.add_parser("setup", parents=[common], help="run HEAD once and keep it as known-good")
    make.add_argument("--command", required=True, help='for example "python train.py --max_iters=100"')
    make.add_argument("--checkpoint", required=True, help="file or folder the command writes")
    make.add_argument("--scorer", required=True, type=Path,
                      help='script that scores $RESEARCH_GUARD_CHECKPOINT and prints {"score", "lower_is_better"}')
    make.add_argument("--link", action="append", default=[], help="ignored data the run needs (repeatable)")
    make.add_argument("--timeout", type=positive, default=120.0, help="seconds")
    make.add_argument("--tolerance", type=positive, default=0.03, help="0.03 allows a 3%% worse score")
    make.add_argument("--reset", action="store_true", help="replace an existing canary and its anchor")
    commands.add_parser("run", parents=[common], help="train the working tree and compare it with known-good")
    commands.add_parser("status", parents=[common], help="show the saved records")
    args = parser.parse_args(argv)
    try:
        if args.action == "setup":
            record = setup(args.repo, args.command, args.checkpoint, args.scorer, args.link, args.timeout,
                           args.tolerance, args.reset)
            result = {"status": "recorded", "commit": record["commit"], "score": record["score"],
                      "seconds": record["seconds"], "weight_tensors_learning": len(learned(record)),
                      "optimizer_steps": record["steps"], "data_files": sorted(record["files"])}
            text = (f"Known-good is {record['commit'][:12]}, score {record['score']:.6g} in {record['seconds']} s. "
                    f"Watching {len(learned(record))} learning weight tensors, {record['steps']} optimizer steps and "
                    f"{len(record['files'])} data files.")
            if not record["steps"]:
                text += "\nNo PyTorch optimizer step was seen, so frozen weights cannot be noticed here."
            if not record["files"]:
                text += "\nNo data file was seen being read, so switched data cannot be noticed here."
        elif args.action == "run":
            result = run_canary(args.repo)
            text = "\n".join([f"canary: {result['status']} ({result['seconds']} s)"]
                             + [f"  score {result['score']}, known-good {result['baseline']}, first {result['anchor']}"]
                             * (result["score"] is not None) + [f"  - {reason}" for reason in result["reasons"]])
        else:
            result = status(args.repo)
            text = json.dumps(result, indent=2)
    except (CanaryError, OSError, ValueError) as error:
        print(f"canary: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2) if args.json else text)
    return {"pass": 0, "fail": 1}.get(result["status"], 2) if args.action == "run" else 0


if __name__ == "__main__":
    sys.exit(main())
