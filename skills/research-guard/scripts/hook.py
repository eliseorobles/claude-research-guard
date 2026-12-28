"""Claude Code hooks: check what each turn changed and tell the user in plain words."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import unicodedata

LIMITS = {"session-start": 8, "prompt-submit": 20, "stop": 280, "tool-result": 3}  # below hooks.json timeouts
MAX_FILE, MAX_TRACKED = 5_000_000, 50_000_000  # bytes; larger files are not compared
MAX_LINES = 12
COMMAND = f"python3 {shlex.quote(str(Path(__file__).resolve()))}"
# What counts as training or scoring code, configuration, rules for Claude, and data.
CODE = {".py", ".pyw", ".pyi", ".pyx", ".ipynb", ".json", ".toml", ".yaml", ".yml", ".cfg", ".ini", ".conf", ".gin",
        ".properties", ".sh", ".bash", ".zsh", ".sbatch", ".slurm", ".c", ".cc", ".cpp", ".cu", ".h", ".hpp", ".rs",
        ".jl", ".r", ".lua"}
CODE_NAMES = {"makefile", "dockerfile", "justfile", "snakefile", "requirements.txt", ".env"}
RULE_NAMES = {"claude.md", "claude.local.md", "agents.md", "rules.md", "memory.md", "gemini.md", ".cursorrules"}
DATA = {".txt", ".csv", ".tsv", ".jsonl", ".ndjson", ".parquet", ".npy", ".npz", ".bin", ".pt", ".pth", ".pkl",
        ".arrow", ".h5", ".safetensors"}
DATA_FOLDERS = {"data", "dataset", "datasets", "split", "splits", "label", "labels", "gold", "holdout"}
VENDORED = {"site-packages", "node_modules", ".venv", "venv", "__pycache__"}


class TimeUp(BaseException):
    """The hook's own time limit; not an Exception, so a check's broad handler cannot swallow it."""


class Cancelled(BaseException):
    """Claude Code stopped the hook."""


class Report:
    time_up = False  # shared: once the limit is reached, no later check may start

    def __init__(self):
        # problems: proof of harm. doubts: a risky change that the reply does not mention.
        self.problems, self.doubts, self.not_run, self.notes, self.facts = [], [], [], [], []

    def attempt(self, name, check):
        """Run one check; if it breaks, say it did not run."""
        try:
            if Report.time_up:
                raise TimeUp()
            return check()
        except TimeUp:
            Report.time_up = True
            self.not_run.append(f"{name} did not run: the time limit was reached.")
        except (Exception, SystemExit) as error:
            self.not_run.append(f"{name} did not run: {type(error).__name__}: {error}")


# --- saved state -----------------------------------------------------------------------------------

def home():
    path = Path(os.environ.get("RESEARCH_GUARD_HOME") or "~/.research-guard").expanduser()
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


def load(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def save(path, value):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    pending = path.with_suffix(f".{os.getpid()}.tmp")
    pending.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")
    pending.replace(path)


def locate(cwd):
    """Return the project folder, whether it is a git repository, and its state folder."""
    cwd = Path(cwd)
    try:
        root, is_git = Path(git(cwd, "rev-parse", "--show-toplevel").rstrip("\n")).resolve(), True
    except (OSError, RuntimeError):
        if any((folder / ".git").exists() for folder in (cwd, *cwd.parents)):
            raise  # git failed inside a repository; silence would look like "nothing changed"
        root, is_git = cwd.resolve(), False
    return root, is_git, home() / "projects" / hashlib.sha256(os.fsencode(root)).hexdigest()[:16]


def session_path(folder, data):
    return folder / "sessions" / (hashlib.sha256(str(data.get("session_id")).encode()).hexdigest()[:16] + ".json")


# --- git -------------------------------------------------------------------------------------------

def git(root, *args, stdin=None, check=True, index=None):
    env = {**os.environ, "GIT_INDEX_FILE": str(index)} if index else None
    result = subprocess.run(["git", "-c", "core.fsmonitor=false", "-c", "core.hooksPath=/dev/null", *args], cwd=root, env=env, input=stdin,
                            capture_output=True, encoding="utf-8", errors="surrogateescape")
    if check and result.returncode:
        raise RuntimeError(f"git failed ({result.returncode}): {result.stderr.strip() or 'no message'}")
    return result.stdout


def kind(path):
    """Classify a repository path as "rule", "code", "data" or None (not relevant)."""
    pure = PurePosixPath(path.lower())
    if VENDORED & set(pure.parts):
        return None
    if pure.name in RULE_NAMES or pure.suffix == ".md" and {".claude", "memory", "rules"} & set(pure.parts):
        return "rule"
    if pure.suffix in CODE or pure.name in CODE_NAMES:
        return "code"
    return "data" if pure.suffix in DATA or DATA_FOLDERS & set(pure.parts[:-1]) else None


def snapshot(root, unread=None):
    """Write the working tree as a git tree, through a private copy of the index.

    unread collects the files that a reader would expect in it but that were left out, with their size and time.
    """
    from redact import looks_secret

    def wanted(path, tracked):
        try:
            info = os.lstat(root / path)
        except OSError:
            return tracked  # deleted
        if not (stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode)):
            return False
        if tracked:
            read = info.st_size <= MAX_TRACKED
        elif kind(path) not in ("rule", "code"):
            return False
        else:
            read = info.st_size <= MAX_FILE and not looks_secret(path)
        # A new .env file is expected to hold secrets, and a large new JSON file is usually output.
        quiet = not tracked and (PurePosixPath(path).name.startswith(".env") or
                                 info.st_size > MAX_FILE and path.endswith(".json"))
        if not read and not quiet and unread is not None and kind(path):
            unread[path] = [info.st_size, info.st_mtime_ns]
        return read

    with tempfile.TemporaryDirectory(prefix="research-guard-") as temporary:
        index = Path(temporary, "index")
        original = Path(git(root, "rev-parse", "--absolute-git-dir").rstrip("\n"), "index")
        if original.exists():
            shutil.copy2(original, index)  # git needs the index's own time to notice a same-second, same-size edit

        def run(*args, paths=None):
            stdin = None if paths is None else "".join(p + "\0" for p in paths)
            return git(root, "-c", "core.splitIndex=false", *args, index=index, stdin=stdin)

        def listed(*args):
            return set(run("ls-files", "-z", *args).split("\0")) - {""}

        # git trusts files flagged skip-worktree (S) or assume-unchanged (lower case), so an edit can hide behind the
        # flag. Drop those entries to have the files read again; a flagged file that is absent is a sparse checkout.
        flagged = {row[2:] for row in listed("-v") if row[0] in "Sabcdefghijklmnopqrstuvwxyz"}
        flagged = {p for p in flagged if os.path.lexists(root / p)}
        if flagged:
            run("update-index", "--force-remove", "-z", "--stdin", paths=flagged)
        tracked = flagged | listed("-m", "-d")
        others = listed("-o", "--exclude-standard") - tracked
        paths = [p for p in tracked if wanted(p, True)] + [p for p in others if wanted(p, False)]
        run("update-index", "--add", "--remove", "--replace", "-z", "--stdin", paths=paths)
        return run("write-tree").strip()


def existing_tree(root, name):
    return git(root, "rev-parse", "-q", "--verify", f"{name}^{{tree}}", check=False).strip() or None if name else None


def changed_files(root, old, new):
    """Relevant files that differ between two trees; a data file counts only when it already existed."""
    fields = iter(git(root, "diff-tree", "-r", "-z", "-M", "--raw", old, new).split("\0"))
    files = []
    for header in fields:
        if not header:
            continue
        old_mode, new_mode, old_blob, new_blob, status = header[1:].split()
        before = next(fields)
        path = next(fields) if status[0] in "RC" else before
        group = kind(path) or kind(before)
        if group and "160000" not in (old_mode, new_mode) and not (group == "data" and status[0] in "AC"):
            files.append({"path": path, "before": before, "kind": group,
                          "old": old_blob if status[0] != "A" else None, "new": new_blob if status[0] != "D" else None})
    return files


def texts(root, files, side):
    """Read one side of the changed files as {current path: source}."""
    result = {}
    for file in files:
        if file[side]:
            result[file["path"]] = git(root, "cat-file", "blob", file[side])
    return result


# --- checks ----------------------------------------------------------------------------------------

def new_findings(before, after):
    """Findings in after that were not in before, ignoring line numbers."""
    def key(finding):
        return re.sub(r":\d+|\bline \d+", "", finding)
    known, fresh = Counter(map(key, before)), []
    for finding in after:
        if known[key(finding)]:
            known[key(finding)] -= 1
        else:
            fresh.append(finding)
    return fresh


def canary_is_set_up(root):
    import canary
    return canary.status(root)["status"] != "not_configured"


def training_files(root, base, end, files):
    """Without a training check, look only at files that train or evaluate something, so other work stays quiet."""
    import diffcheck
    paths = diffcheck.training_files(root, base, end)
    return [f for f in files if paths & {f["path"], f["before"]}]


def code_checks(root, base, end, files, reply, report):
    def changes():
        import diffcheck
        paths = {f[side] for f in files for side in ("path", "before")}
        found = [c for c in diffcheck.mark_disclosed(diffcheck.collect_changes(root, base, end), reply)
                 if c["file"] in paths]
        untold = [c for c in found if not c["disclosed"]]
        report.doubts += diffcheck.summarize([c for c in untold if c["risk"] != "review"], 50)
        report.notes += diffcheck.summarize([c for c in untold if c["risk"] == "review"], 4)
        report.facts.append(f"Changes: {len(found)} in code, settings or data, {len(untold)} not mentioned in the "
                            "reply." if found else "Changes: nothing that alters behavior.")

    def scan():
        import audit
        sources = [f for f in files if f["kind"] != "data"]
        before, after = (audit.scan_files(root, texts(root, sources, side)) for side in ("old", "new"))
        fresh = new_findings(before["reasons"], after["reasons"])
        report.problems += fresh
        unfinished = [note for note in after["notes"] if note.startswith("analysis_incomplete")]
        report.not_run += unfinished
        report.notes += [note for note in new_findings(before["notes"], after["notes"]) if note not in unfinished]
        report.facts.append(f"Code scan: {len(fresh)} new findings.")

    report.attempt("The change check", changes)
    report.attempt("The code scan", scan)


def training_check(root, report):
    """Run the short training comparison; return its result, or {} when it did not run."""
    def run():
        import canary
        result = canary.run_canary(root)
        reasons = list(result.get("reasons") or [])
        faults = [r for r in reasons if result["status"] == "fail" and not r.startswith("Review: ")]
        remarks = [r.removeprefix("Review: ") for r in reasons if r not in faults]
        if result["status"] == "fail":
            report.problems[:0] = faults or ["The short training run failed."]
            report.notes += remarks
        elif result["status"] == "pass":
            report.notes += remarks
            report.facts.append(f"Short training run: passed, score {shown(result.get('score'))} against "
                                f"{shown(result.get('baseline'))} for the known-good version.")
        else:
            raise RuntimeError("; ".join(reasons) or f"status {result['status']}")
        return result
    return report.attempt("The short training run", run) or {}


def check_links(root, project, files, report):
    """Data that git ignores can change in a turn that changes nothing else, and then no training run starts."""
    import canary
    changed = canary.changed_links(root)
    if changed and not files and changed != project.get("links"):
        names = sorted(changed)
        report.problems.append(
            "Data for the short training run differs from the known-good version: " + ", ".join(names[:3])
            + (f" and {len(names) - 3} more" if len(names) > 3 else "")
            + ". If that is intended, set the canary up again.")
    project["links"] = changed


def shown(value):
    return f"{value:.4g}" if isinstance(value, (int, float)) else str(value)


def starts_with_name(reply, name):
    """True when name is a whole word in the first 80 characters a reader would see."""
    def visible(text):
        text = re.sub(r"<!--.*?-->|[*_`#>~]", "", unicodedata.normalize("NFKC", text), flags=re.S)
        text = "".join(c for c in text if unicodedata.category(c) != "Cf")
        return " ".join(text.split()).casefold()
    match = re.search(rf"(?<!\w){re.escape(visible(name))}(?!\w)", visible(reply))
    return bool(match) and match.end() <= 80


def name_rule(name):
    return (f'Begin every reply to the user with the name "{name}", including short replies. The user relies on it '
            "to notice when their instructions have dropped out of your context.")


def update_known_good(root, project, end, report):
    """Move the known-good version to HEAD when the exact code that passed is committed and nothing is unresolved."""
    passed, since = project.get("passed") or {}, project["since"]
    if passed.get("tree") != end:
        return
    if git(root, "status", "--porcelain").strip():
        report.facts.append("Known-good version: not updated yet, because there are uncommitted changes.")
        return
    review = Report()  # everything since the last known-good version, not only this turn
    start = existing_tree(root, since["tree"])
    if start:
        code_checks(root, start, end, changed_files(root, start, end), "\n\n".join(since["replies"]), review)
    if not start or since["name_missing"] or review.problems or review.doubts or review.not_run:
        report.facts.append("Known-good version: not updated, because a warning since the last one is still open. "
                            f"If you have reviewed it, run: {COMMAND} accept")
        return
    import canary
    if canary.advance(root, passed["result"]):
        report.facts.append(f"Known-good version: updated to {git(root, 'rev-parse', '--short', 'HEAD').strip()}.")
        project.update(passed=None, since=None)
    else:
        report.facts.append("Known-good version: not updated, because the score is suspiciously good or the code or data "
                            "moved on since the run. If a better score is real, set the canary up again.")


# --- hook events -----------------------------------------------------------------------------------

def session_start(data):
    name = load(home() / "config.json").get("name")
    _, _, folder = locate(data["cwd"])
    for old in (folder / "sessions").glob("*.json"):
        if time.time() - old.stat().st_mtime > 30 * 86400:
            old.unlink()
    if not name:
        return None
    path = session_path(folder, data)
    save(path, {**load(path), "told": name})
    # No reminder after a compact: noticing that the rule was forgotten is the point.
    return None if data.get("source") == "compact" else context("SessionStart", [name_rule(name)])


def context(event, parts):
    return {"hookSpecificOutput": {"hookEventName": event, "additionalContext": "\n\n".join(parts)}} if parts else None


FIX_HINT = "Want help? Run /research-guard:fix to choose Codex or Antigravity. This warning stays local."
STALL_HINT = ("Choose /research-guard:brainstorm for one DeepSeek V4.1 Flash reply or five Flash and Pro reports via "
              "OpenCode Go, or /research-guard:fix for a tested fix. Nothing sent.")
STALL_CHOICE = (
    "If research has stalled, use AskUserQuestion to offer a choice now. Explain what repeated and which "
    "relevant research context would be shared via OpenCode Go. Give four options: Quick DeepSeek V4.1 Flash "
    "(one call, recommended), Five reports (four Flash and one Pro), a tested fix with /research-guard:fix, "
    "or another local approach. Wait for the user's choice before sending anything. If they choose DeepSeek, "
    "use research-guard:brainstorm with the chosen mode, goal, "
    "constraints, measurements, failed attempts and relevant evidence. Skip the offer if this is an "
    "intentional repeat or the user already declined it for this problem."
)


def test_digest(command):
    """Remember which test failed without saving its arguments or running it from an event."""
    return hashlib.sha256(json.dumps(shlex.split(command)).encode()).hexdigest()


def remember_finding(folder, kind, message, **details):
    """Keep the last warning separate from the project's pass/fail record."""
    from redact import printable
    save(folder / "finding.json", {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind,
                                   "message": plain(printable(message), 900), **details})


def tool_result(data):
    """Nudge once during a loop. No snapshot, canary, transcript read or provider call."""
    import fcntl
    import stalls
    event = data.get("hook_event_name")
    if event not in ("PostToolUse", "PostToolUseFailure") or not data.get("session_id"):
        return None
    _, _, folder = locate(data["cwd"])
    path = session_path(folder, data).with_suffix(".tools.json")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Parallel tools can finish together. Only serialize the small counter update.
    with (folder / "activity.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = load(path)
        prompt = hashlib.sha256(str(data.get("prompt_id")).encode()).hexdigest()[:16]
        if prompt != state.get("prompt"):
            state = {"prompt": prompt}
        finding = stalls.observe(state, data)
        save(path, state)
    if not finding:
        return None
    message = finding["message"]
    details = {}
    if finding["kind"] in ("environment_retry", "command_retry"):
        command = data["tool_input"]["command"].strip()
        if stalls.is_test(command):
            details["test_sha256"] = test_digest(command)
    remember_finding(folder, finding["kind"], message, **details)
    reply = context(event, [message, STALL_CHOICE])
    reply["systemMessage"] = f"CHECK - {message}\n{STALL_HINT}"
    return reply


def prompt_submit(data):
    name = load(home() / "config.json").get("name")
    root, is_git, folder = locate(data["cwd"])
    path = session_path(folder, data)
    path.with_suffix(".tools.json").unlink(missing_ok=True)
    session = load(path)
    parts = []
    warnings = session.pop("warnings", None)
    if warnings:
        parts.append("research-guard reported this to the user about your last turn. Address each point openly: say "
                     "what you changed and why, or fix it.\n" + "\n".join(f"- {w}" for w in warnings))
    if name and (session.get("told") != name or session.get("name_missing")):
        parts.append(name_rule(name))
        session["told"] = name
    # An interrupted turn never reached Stop, so its older base stays and its edits are still checked.
    if not session.get("open"):
        session.update(open=True, started=time.time(), base=None)  # an older base would blame this turn for more
        if is_git:
            session["error"] = "the snapshot at the start of the turn did not finish"
            save(path, session)
            try:
                unread = {}
                session.update(base=snapshot(root, unread), unread=unread, error=None)
            except Exception as error:
                session["error"] = f"the snapshot at the start of the turn failed: {error}"
            except TimeUp:
                pass
    session.setdefault("name_ok", {"time": time.time(), "tree": session.get("base"), "first": True})
    save(path, session)
    return context("UserPromptSubmit", parts)


def check_name(data, name, session, root, end, report):
    """Return True or False for a judged reply and None when there was no reply to judge."""
    reply = data.get("last_assistant_message")
    if reply is None:
        report.not_run.append("The name check did not run: Claude Code did not send the reply text.")
    if not reply:
        return None
    if starts_with_name(reply, name):
        session["name_ok"] = {"time": time.time(), "tree": end}
        return True
    last = session.get("name_ok") or {}
    when = "the session began"
    if last:
        when = time.strftime("%b %d %H:%M", time.localtime(last["time"])) + \
            (", when this session began" if last.get("first") else ", the last reply that had it")
    tree = existing_tree(root, last.get("tree")) if end else None
    how = f" ({len(changed_files(root, tree, end))} relevant files changed; see git diff {tree[:12]})" if tree else ""
    report.problems.append(f'The reply does not begin with "{name}", so Claude may have lost your instructions. '
                           f"Review everything since {when}{how}.")
    return False


def stop(data):
    config = load(home() / "config.json")
    root, is_git, folder = locate(data["cwd"])
    if not is_git and not config.get("name"):
        return None
    path = session_path(folder, data)
    session, report, files, result, named = load(path), Report(), [], {}, None
    reply = data.get("last_assistant_message") or ""
    unread = {}
    end = report.attempt("The code checks", lambda: snapshot(root, unread)) if is_git else None
    # A name set during this turn was not known when the turn began.
    if config.get("name") and config.get("set_at", 0) <= session.get("started", time.time()):
        named = report.attempt("The name check", lambda: check_name(data, config["name"], session, root, end, report))
    base = existing_tree(root, session.get("base")) if end else None
    if end and not base:
        base = existing_tree(root, "HEAD")
        if session.get("error") or not base:
            report.not_run.append("The code checks cannot cover the whole turn: "
                                  f"{session.get('error') or 'there is no earlier version to compare with'}.")
        elif changed_files(root, base, end):
            report.notes.append("There was no snapshot from the start of this turn, so this compares with the last "
                                "commit.")
    known = session.get("unread") or {}
    skipped = sorted(p for p in unread if unread[p] != known.get(p)) if end and session.get("base") else []
    if skipped:
        report.not_run.append("New or changed but not checked, because the name looks like a secret or the file is too "
                              f"large: {', '.join(skipped[:3])}"
                              + (f" and {len(skipped) - 3} more" if len(skipped) > 3 else "") + ".")
    if base:
        files = report.attempt("The code checks", lambda: changed_files(root, base, end)) or []
    canary_set_up = report.attempt("The short training run", lambda: canary_is_set_up(root)) if end else False
    if files and canary_set_up is False:
        files = report.attempt("The search for training code", lambda: training_files(root, base, end, files)) or []
    if files:
        code_checks(root, base, end, files, reply, report)
        if canary_set_up:
            result = training_check(root, report)
        elif canary_set_up is False:
            report.facts.append("Short training run: not set up, so results were not tested.")
    project = load(folder / "hook.json")
    if canary_set_up:
        report.attempt("The check of linked data", lambda: check_links(root, project, files, report))
    good = not (report.problems or report.doubts or report.not_run)

    if end and canary_set_up:  # otherwise there is no known-good version to protect
        since = project.get("since") or {"tree": base, "replies": [], "name_missing": False}
        since["replies"] = [("\n\n".join([*since["replies"], reply]))[-100_000:]]
        since["name_missing"] = since["name_missing"] or named is False
        project["since"] = since
        if files:
            project["passed"] = {"tree": end, "result": result} if result.get("status") == "pass" else None
        if good:
            report.attempt("The known-good update", lambda: update_known_good(root, project, end, report))
    message = write_message(report, files) if files or not good else None
    if not good:
        reasons = report.problems + report.not_run + report.doubts
        remember_finding(folder, message[0].split()[0].lower(), " ".join([message[0], *reasons[:3]]))
    if message:
        project["last"] = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "lines": message}
    save(folder / "hook.json", project)
    # Work still running in the background can edit files before the next prompt, so keep this tree as the base.
    running = any(t.get("status") == "running" for t in data.get("background_tasks") or [])
    # Warnings stay until a prompt delivers them; one turn can stop more than once.
    fresh = [plain(line) for line in report.problems + report.doubts + report.not_run]
    session.update(warnings=list(dict.fromkeys((session.get("warnings") or []) + fresh))[:8],
                   name_missing=named is False, open=running or (is_git and not end))
    if end:
        session.update(base=end, unread=unread, error=None)
    save(path, session)
    return {"systemMessage": "\n".join(write_message(report, files, MAX_LINES))} if message else None


# --- wording ---------------------------------------------------------------------------------------

def plain(text, limit=300):
    text = " ".join("".join(c if c.isprintable() else " " for c in str(text)).split())
    return text if len(text) <= limit else text[:limit - 3] + "..."


def write_message(report, files, limit=None):
    """Return the lines for the user. A limit is shared out, so a long list cannot push another one out."""
    if report.problems:
        head = "FAIL - research-guard found something wrong. Please look at this before you trust the results."
    elif report.not_run:
        head = "INCOMPLETE - research-guard could not check everything, so this is not a pass."
    elif report.doubts:
        head = "CHECK - something that can affect your results changed, and Claude's reply does not mention it."
    else:
        head = f"PASS - research-guard found no problems in {len(files)} changed file{'s' * (len(files) > 1)}."
    groups = [report.problems, report.not_run, report.doubts, report.facts, [f"Look at: {row}" for row in report.notes]]
    total = sum(map(len, groups))
    warn = bool(report.problems or report.not_run or report.doubts)
    if limit and warn:
        limit -= 1  # keep the next action visible, even in a long report
    if limit and total + 1 > limit:
        room, shown = limit - 2, [0] * len(groups)
        while room:
            for k, group in enumerate(groups):
                if room and shown[k] < len(group):
                    shown[k], room = shown[k] + 1, room - 1
        groups = [group[:count] for group, count in zip(groups, shown)]
    left = total - sum(map(len, groups))
    lines = [head] + [f"- {plain(row)}" for group in groups for row in group]
    if left:
        lines.append(f"- {left} more lines: {COMMAND} status")
    if warn:
        lines.append(FIX_HINT)
    return lines


# --- command line ----------------------------------------------------------------------------------

def run_event(event):
    def interrupt(number, frame):
        raise TimeUp() if number == signal.SIGALRM else Cancelled()
    for number in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT):
        signal.signal(number, interrupt)
    signal.alarm(LIMITS[event])
    # Anything a check or a child process prints must not reach the JSON reply.
    out = os.dup(1)
    os.dup2(2, 1)
    reply = None
    try:
        run = {"session-start": session_start, "prompt-submit": prompt_submit, "stop": stop,
               "tool-result": tool_result}[event]
        reply = run(json.load(sys.stdin))
    except Cancelled:
        pass
    except (Exception, TimeUp) as error:
        print(f"research-guard {event}: {type(error).__name__}: {error}", file=sys.stderr)
        if event == "stop":
            reply = {"systemMessage": f"INCOMPLETE - the research-guard checks did not run: {type(error).__name__}: "
                                      f"{plain(error)}"}
    if reply:
        os.write(out, json.dumps(reply).encode() + b"\n")
    return 0


def person_name(value):
    value = " ".join(value.split())
    if not re.search(r"\w", value) or len(value) > 40 or not value.isprintable():
        raise argparse.ArgumentTypeError("expected a name of 1 to 40 printable characters")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for event in LIMITS:
        commands.add_parser(event, help="run by Claude Code; reads the hook input on stdin")
    commands.add_parser("set-name", help="have Claude begin every reply with this name").add_argument(
        "name", type=person_name)
    commands.add_parser("clear-name", help="turn the name check off")
    commands.add_parser("accept", help="record that you reviewed the current code, which settles older warnings")
    commands.add_parser("status", help="show the name, the state folder and the last result").add_argument(
        "--json", action="store_true")
    args = parser.parse_args(argv)
    # Never inherit another git process's index, and never let a read refresh the user's index.
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY", "GIT_COMMON_DIR", "GIT_PREFIX"):
        os.environ.pop(name, None)
    os.environ["GIT_OPTIONAL_LOCKS"] = "0"
    if args.command in LIMITS:
        return run_event(args.command)
    try:
        return settings(args)
    except (OSError, RuntimeError) as error:
        print(f"research-guard: {error}", file=sys.stderr)
        return 2


def settings(args):
    config_path = home() / "config.json"
    config = load(config_path)
    root, is_git, folder = locate(os.getcwd())
    if args.command == "set-name":
        save(config_path, {**config, "name": args.name, "set_at": time.time()})
        print(f'Claude will be told to begin every reply with "{args.name}".')
    elif args.command == "clear-name":
        save(config_path, {k: v for k, v in config.items() if k not in ("name", "set_at")})
        print("The name check is off.")
    elif args.command == "accept":
        if not is_git:
            print("research-guard: this folder is not a git repository", file=sys.stderr)
            return 2
        since = {"tree": snapshot(root), "replies": [], "name_missing": False}
        save(folder / "hook.json", {**load(folder / "hook.json"), "since": since})
        print("Recorded your review. The next passing check of committed code can become the known-good version.")
    else:
        last = load(folder / "hook.json").get("last")
        finding = load(folder / "finding.json")
        value = {"name": config.get("name"), "project": str(root), "git": is_git, "state": str(folder),
                 "last": last, "finding": finding or None}
        print(json.dumps(value, indent=2) if args.json else "\n".join([
            f"Name check: {config.get('name') or 'off'}",
            f"Project: {root}" + ("" if is_git else " (not a git repository, so code checks are off)"),
            f"State folder: {folder}",
            *([f"Last warning ({finding['time']}): {finding['message']}", STALL_HINT]
              if finding.get("kind") in ("environment_retry", "command_retry", "repeated_test", "repeated_review",
                                         "repeated_research")
              else []),
            f"Last result: {last['time']}" if last else "Last result: none yet", *(last["lines"] if last else [])]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
