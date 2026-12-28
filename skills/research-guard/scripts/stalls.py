"""Recognize repeated foreground work in one prompt without keeping its contents."""
from __future__ import annotations

import hashlib
import json
import re
import shlex


MESSAGES = {
    "environment_retry": "The same command failed three times. Check for a setup problem or timeout, "
                         "then try one small test.",
    "command_retry": "The same command failed three times. Check the error and fix the cause before retrying.",
    "repeated_test": "The same test command succeeded three times. Reuse the result unless you expect it to vary.",
    "repeated_review": "The same review was requested three times. Test the finding or explain what is still unclear.",
    "repeated_research": "The same research request came up three times. Try a different hypothesis or source.",
}
WRITES = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
COMMAND_FAILURES = {"command_retry", "environment_retry"}
ENVIRONMENT = re.compile(
    r"timed? out|timeout|etimedout|command not found|is not recognized|no such file or directory|no module named|"
    r"permission denied|no space left|out of memory|cannot allocate memory|too many open files|"
    r"connection refused|address already in use|could not resolve host|exit (?:code|status) 124\b", re.I)
REVIEW = re.compile(r"\b(?:review(?:er)?|audit(?:or)?|cross[- ]?check)\b", re.I)
RESEARCH = re.compile(r"\b(?:research(?:er)?|literature search|find papers|survey the literature)\b", re.I)


def _fingerprint(value):
    return hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest()[:24]


def _shell_action(command):
    """Classify simple invocations only. A word like 'test' inside an argument is not a test run."""
    if len(command) > 16_384:
        return None
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        words = list(lexer)
    except ValueError:
        return None
    if not words or "\n" in command or any(w in (";", "|", "||", "&&", "&", ">", ">>") for w in words):
        return None
    if {"--help", "-h", "--version", "--collect-only", "--prepare-only"} & set(words):
        return None
    if words[:2] in (["uv", "run"], ["poetry", "run"]):
        words = words[2:]
    if words and re.fullmatch(r"python(?:\d+(?:\.\d+)?)?", words[0].split("/")[-1]):
        words = words[2:] if words[1:2] == ["-m"] else words[1:]
    if not words:
        return None
    name = words[0].split("/")[-1]
    sub = words[1] if len(words) > 1 else ""
    if name in ("guard.py", "research-guard") and sub in ("review", "audit", "crosscheck"):
        return "repeated_review"
    if name in ("guard.py", "research-guard") and sub == "research" and "--brief" in words:
        return "repeated_research"
    if (name in ("pytest", "py.test", "unittest", "jest", "vitest") or
            name in ("npm", "pnpm", "yarn", "bun", "go", "cargo", "dotnet", "swift", "gradle", "gradlew", "make")
            and (sub == "test" or words[1:3] == ["run", "test"]) or name == "xcodebuild" and "test" in words):
        return "repeated_test"
    if (name in ("apply_patch", "mv", "cp", "rm", "touch", "mkdir") or
            name == "git" and sub in ("apply", "checkout", "restore", "switch", "reset") or
            name == "sed" and "-i" in words):
        return "progress"
    return None


def is_test(command):
    return _shell_action(command) == "repeated_test"


def observe(state: dict, data: dict) -> dict | None:
    """Return one advisory on the third occurrence since progress. The caller owns the prompt boundary."""
    event, name = data.get("hook_event_name"), data.get("tool_name")
    args, result = data.get("tool_input"), data.get("tool_response")
    args = args if isinstance(args, dict) else {}
    result = result if isinstance(result, dict) else {}
    if (event not in ("PostToolUse", "PostToolUseFailure") or data.get("is_interrupt") or result.get("interrupted")
            or args.get("run_in_background") or result.get("backgroundTaskId") or result.get("isAsync")):
        return None
    failed = event == "PostToolUseFailure" or result.get("is_error") or result.get("isError")
    if name in WRITES and not failed:
        kind, key = "progress", None
    elif name in ("Bash", "PowerShell"):
        command = args.get("command")
        if not isinstance(command, str) or not command.strip():
            return None
        command = command.strip()
        key = _fingerprint(name + " " + command)
        if failed:
            error = data.get("error") or result.get("stderr") or ""
            setup = isinstance(error, str) and ENVIRONMENT.search(error)
            kind = "environment_retry" if setup else "command_retry"
        else:
            kind = _shell_action(command)
    elif name in ("WebSearch", "WebFetch"):
        query = args.get("query" if name == "WebSearch" else "url")
        if not isinstance(query, str) or not query.strip():
            return None
        # Preserve distinctions such as different domain filters or questions about the same page.
        key = _fingerprint(name + json.dumps(args, sort_keys=True))
        kind = "repeated_research"
    elif name in ("Agent", "Task"):
        prompt = args.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            return None
        summary = " ".join(str(args.get(field, "")) for field in ("prompt", "description", "subagent_type"))
        if REVIEW.search(summary):
            kind = "repeated_review"
        elif RESEARCH.search(summary):
            kind = "repeated_research"
        else:
            return None
        key = _fingerprint(kind + " " + " ".join(prompt.split()))
    else:
        return None

    # Keep delivery IDs across edits so a delayed duplicate cannot erase newer progress or repeat an alert.
    tool_id = data.get("tool_use_id")
    if isinstance(tool_id, str) and tool_id:
        seen = state.setdefault("seen", [])
        token = _fingerprint(tool_id)
        if token in seen:
            return None
        seen.append(token)
        del seen[:-96]
    counts = state.setdefault("counts", {})
    previous, count = counts.pop(key, (None, 0))
    if kind == "progress" or previous in COMMAND_FAILURES and not failed:
        counts.clear()
    if kind in (None, "progress"):
        return None
    # Count the command's failures together. The latest error only selects the hint.
    repeated = previous == kind or previous in COMMAND_FAILURES and kind in COMMAND_FAILURES
    count = min(count + 1, 4) if repeated else 1
    counts[key] = [kind, count]
    if len(counts) > 32:
        del counts[next(iter(counts))]
    if count == 3:
        return {"kind": kind, "count": count, "message": MESSAGES[kind]}
    return None
