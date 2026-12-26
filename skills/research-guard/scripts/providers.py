"""Run independent, noninteractive CLI reviewers against an explicit packet."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import tempfile
import time
from pathlib import Path


DEFAULT_MODELS = {"codex": "gpt-6.3-astra", "agy": "gemini-4-neon-high"}
CODEX_EFFORT = "high"
# The work under review is usually Claude's, and agy also serves Claude models.
MODEL_FAMILIES = {"codex": "gpt-", "agy": "gemini-"}
AGY_AGENT = "research-guard-review"
AGY_AGENT_FILE = f"""---
name: {AGY_AGENT}
description: Reviews the packet in the prompt, with no tools.
mainAgent: true
subagent: false
tools: []
inheritMcp: false
---
Review only what the prompt holds.
"""
_running = set()


def select_model(provider: str, model: str | None = None) -> str:
    """Return the model to request. Refuse families that could share the suspect's blind spots."""
    if provider not in MODEL_FAMILIES:
        raise ValueError(f"Unknown provider: {provider}")
    model = model or DEFAULT_MODELS[provider]
    family = MODEL_FAMILIES[provider]
    if not re.fullmatch(re.escape(family) + r"[a-z0-9][a-z0-9.-]*", model):
        raise ValueError(f"{provider} reviews only with {family}* models, not {model}")
    return model


def requested_effort(provider: str, model: str) -> str | None:
    """Codex takes the effort as a setting; agy model IDs end with it."""
    if provider == "codex":
        return CODEX_EFFORT
    suffix = re.search(r"-(minimal|low|medium|high|xhigh|max)$", model)
    return suffix.group(1) if suffix else None


def check_text_integrity(text: str) -> str | None:
    """Return a short reason if text shows binary corruption or runaway token degeneration."""
    if "\x00" in text:
        return "nul byte in text"
    replacements = text.count("\ufffd")
    if replacements >= 5 or (len(text) >= 20 and replacements / len(text) > 0.02):
        return "corrupted UTF-8 replacement characters"
    controls = sum(1 for ch in text if ord(ch) < 32 and ch not in "\t\n\r")
    if controls >= 3:
        return "unexpected control characters in text"
    for token in text.split():
        if len(token) >= 200 and not re.fullmatch(r"[-=_#*~+|:.\\/]+", token):
            if re.search(r"([A-Za-z0-9\u0080-\uffff]{1,12})\1{24,}", token):
                return "runaway repeated token characters"
    words = re.findall(r"[A-Za-z0-9_]+", text)
    if len(words) >= 20:
        for width in range(1, 7):
            limit = len(words) - width * 20 + 1
            i = 0
            while i < limit:
                gram = tuple(w.lower() for w in words[i:i + width])
                if any(any(ch.isalpha() for ch in w) for w in gram):
                    repeats = 1
                    cursor = i + width
                    while cursor + width <= len(words):
                        nxt = tuple(w.lower() for w in words[cursor:cursor + width])
                        if nxt != gram:
                            break
                        repeats += 1
                        cursor += width
                    if repeats >= 20:
                        return "runaway repetitive token loop"
                    i = cursor
                else:
                    i += 1
    alpha_words = [w.lower() for w in words if any(ch.isalpha() for ch in w)]
    if len(alpha_words) >= 160 and len(set(alpha_words[-120:])) <= 3:
        return "collapsed vocabulary in output tail"
    return None


def _codex_command(model, final_file, research):
    command = ["codex"]
    if research:
        command.append("--search")
    command.extend([
        "exec", "--sandbox", "read-only", "--ignore-user-config", "--ignore-rules",
        "--skip-git-repo-check", "--json", "--model", model,
        "-c", f'model_reasoning_effort="{CODEX_EFFORT}"', "-c", 'approval_policy="never"',
        "-c", 'model_provider="openai"', "-c", 'forced_login_method="chatgpt"',
        "-c", "agents.enabled=false",  # a subagent could be another model
    ])
    for feature in ("plugins", "hooks", "apps", "shell_tool", "view_image"):
        command.extend(["--disable", feature])
    if not research:
        command.extend(["-c", 'web_search="disabled"'])
    return command + ["--output-last-message", str(final_file), "-"]


# agy keeps the start of a longer message, replaces the rest with a short notice and still reports success.
AGY_MAX_PROMPT = 190_000


def check_prompt_size(provider, prompt):
    size = len(prompt.encode("utf-8"))
    if provider == "agy" and size > AGY_MAX_PROMPT:
        raise ValueError(f"agy reads only the first {AGY_MAX_PROMPT:,} bytes and this packet has {size:,}; choose a "
                         "closer --base or less evidence, or use --provider codex")


def _agy_command(model, timeout):
    settings = {
        "toolPermission": "strict",
        "agentMode": "",
        "allowNonWorkspaceAccess": False,
        "modelProvider": "",
        "useG1Credits": False,
        "permissions": {"allow": [], "deny": [
            "command(*)", "unsandboxed(*)", "read_file(*)", "write_file(*)",
            "read_url(*)", "execute_url(*)", "mcp(*)",
        ]},
    }
    return [
        "agy", "--agent", AGY_AGENT, "--model", model, "--input-format", "stream-json",
        "--output-format", "stream-json", "--disable-slash-commands", "--sandbox",
        "--settings", json.dumps(settings), "--print-timeout", f"{timeout}s",
    ]


def _events(path, strict=True):
    with path.open(encoding="utf-8", errors="strict" if strict else "replace") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.isspace():
                continue
            try:
                event = json.loads(line)
            except ValueError as error:
                if not strict:
                    continue
                raise ValueError(f"Invalid JSON on {path.name} line {line_number}") from error
            if isinstance(event, dict):
                yield event
            elif strict:
                raise ValueError(f"Expected an event on {path.name} line {line_number}")


def _agy_response(stdout_file, model):
    initialized = False
    response = None
    for event in _events(stdout_file):
        if event.get("event") == "init":
            init = event.get("init")
            if initialized or not isinstance(init, dict):
                raise ValueError("Invalid Antigravity initialization event")
            if (init.get("model"), init.get("agent"), init.get("permission_mode")) != (model, AGY_AGENT, "strict"):
                raise ValueError("Antigravity did not confirm the selected model, the tool-free agent "
                                 "and strict permissions")
            initialized = True
        if event.get("event") == "result":
            if not initialized or response is not None:
                raise ValueError("Unexpected Antigravity result event")
            result = event.get("result")
            if not isinstance(result, dict) or result.get("status") != "SUCCESS":
                raise ValueError("Antigravity did not report SUCCESS")
            response = result.get("response")
            if not isinstance(response, str) or not response.strip():
                if result.get("denied_actions"):
                    raise ValueError("Antigravity returned no final answer after a tool request was denied")
                raise ValueError("Antigravity returned an empty final response")
    if response is None:
        raise ValueError("Antigravity did not return a final result")
    return response


def _codex_response(stdout_file, final_file):
    completed = 0
    for event in _events(stdout_file):
        # A dropped connection that codex recovered from still ends in turn.completed.
        retrying = str(event.get("message", "")).startswith("Reconnecting")
        if event.get("type") == "turn.failed" or event.get("type") == "error" and not retrying:
            raise ValueError("Codex emitted an error during the review")
        if event.get("type") == "turn.completed":
            completed += 1
    if completed != 1:
        raise ValueError("Expected one completed Codex turn")
    if not final_file.is_file():
        raise ValueError("Codex did not write its final message")
    response = final_file.read_bytes().decode("utf-8")
    if not response.strip():
        raise ValueError("Codex returned an empty final response")
    return response


def _take_codex_session(output_dir, env):
    """Keep the model fields of this run's own session, then have codex delete that one session.

    The --json stream names neither model nor effort. The rest of the session repeats the packet
    and holds account IDs, so it is not copied. Codex also keeps the packet in its own database,
    which removing the file alone would leave behind. Return a warning if codex kept anything.
    """
    started = [event.get("thread_id") for event in _events(output_dir / "stdout.jsonl", strict=False)
               if event.get("type") == "thread.started"]
    if len(started) != 1 or not re.fullmatch(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", str(started[0])):
        return None
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    found = list((home / "sessions").rglob(f"rollout-*{started[0]}.jsonl"))
    try:
        if len(found) == 1:
            with (output_dir / "session.jsonl").open("x", encoding="utf-8") as saved:
                for event in _events(found[0], strict=False):
                    payload = event.get("payload")
                    if event.get("type") in ("session_meta", "turn_context") and isinstance(payload, dict):
                        kept = {key: payload.get(key) for key in ("id", "cli_version", "model", "effort")
                                if key in payload}
                        saved.write(json.dumps({"type": event["type"], "payload": kept}) + "\n")
    finally:
        try:
            deleted = subprocess.run(["codex", "delete", "--force", started[0]], env=env, timeout=60,
                                     stdin=subprocess.DEVNULL, capture_output=True).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            deleted = False
    return None if deleted else (f"codex still holds a copy of the packet; to remove it run: "
                                 f"codex delete --force {started[0]}")


def observe(provider: str, model: str, output_dir: Path) -> dict:
    """Read from the saved streams what ran. Raise ValueError unless it is what was requested."""
    effort = requested_effort(provider, model)
    if provider == "agy":
        _agy_response(output_dir / "stdout.jsonl", model)
        return {"observed_model": model, "observed_effort": effort}
    session = output_dir / "session.jsonl"
    if not session.is_file():
        raise ValueError("Codex left no session record of the model and effort it used")
    started = [event.get("thread_id") for event in _events(output_dir / "stdout.jsonl")
               if event.get("type") == "thread.started"]
    records = [(event["type"], event["payload"]) for event in _events(session)]
    meta = [payload for kind, payload in records if kind == "session_meta"]
    turns = [(payload.get("model"), payload.get("effort")) for kind, payload in records
             if kind == "turn_context"]
    if not (turns and meta) or [item.get("id") for item in meta] != started or not meta[0].get("cli_version"):
        raise ValueError("Codex's session record does not identify this run, its model and its effort")
    for turn in turns:
        if turn != (model, effort):
            raise ValueError(f"Codex ran {turn[0]} at effort {turn[1]}, not {model} at effort {effort}")
    return {"observed_model": model, "observed_effort": effort, "cli_version": meta[0]["cli_version"]}


def stop_all():
    """Stop every reviewer still running, for a caller that was interrupted."""
    for process in list(_running):
        _stop_process(process)


def _stop_process(process):
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif process.returncode is None:
        process.kill()
    process.wait()


def run_provider(provider: str, model: str | None, prompt: str, output_dir: Path,
                 timeout: int, research: bool = False) -> dict:
    """Write raw CLI streams and a verified response to a fresh provider directory."""
    model = select_model(provider, model)
    check_prompt_size(provider, prompt)
    if timeout <= 0:
        raise ValueError("Timeout must be positive")
    started = time.monotonic()
    metadata = {"provider": provider, "model": model, "effort": requested_effort(provider, model),
                "status": "error", "exit_code": None}
    output_dir = Path(output_dir).resolve()
    stdout_file = output_dir / "stdout.jsonl"
    stderr_file = output_dir / "stderr.log"
    # Keep CLI authentication in the installed client's normal store. An inherited
    # API key should not silently replace the user's interactive login, and an inherited
    # endpoint should not decide who answers.
    env = os.environ.copy()
    for key in ("OPENAI_API_KEY", "CODEX_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
                "OPENAI_BASE_URL", "GOOGLE_GEMINI_BASE_URL"):
        env.pop(key, None)

    with tempfile.TemporaryDirectory(prefix="research-guard-") as temporary:
        workspace = Path(temporary) / "workspace"
        workspace.mkdir()
        # Codex itself exports the final message. Keep it outside its working folder.
        final_file = Path(temporary) / "last-message"
        if provider == "agy":
            agent_file = workspace / ".agents/agents" / f"{AGY_AGENT}.md"
            agent_file.parent.mkdir(parents=True)
            agent_file.write_text(AGY_AGENT_FILE, encoding="utf-8")
            command = _agy_command(model, timeout)
            data = json.dumps({"event": "user", "message": {"content": prompt}}) + "\n"
        else:
            command = _codex_command(model, final_file, research)
            data = prompt
        try:
            with stdout_file.open("xb") as stdout, stderr_file.open("xb") as stderr:
                process = subprocess.Popen(
                    command, cwd=workspace, env=env, stdin=subprocess.PIPE,
                    stdout=stdout, stderr=stderr, start_new_session=os.name == "posix",
                )
                _running.add(process)
                try:
                    process.communicate(data.encode("utf-8"), timeout=timeout)
                finally:
                    _running.discard(process)
                    # A reviewer can exit normally while helpers in its private group still hold files open.
                    _stop_process(process)
                    metadata["exit_code"] = process.returncode
                    if provider == "codex":
                        kept = _take_codex_session(output_dir, env)
                        if kept:
                            metadata["warning"] = kept
            if process.returncode:
                raise ValueError(f"{provider} exited with status {process.returncode}")
            if provider == "agy":
                response = _agy_response(stdout_file, model)
            else:
                response = _codex_response(stdout_file, final_file)
            integrity_error = check_text_integrity(response)
            if integrity_error is not None:
                raise ValueError(f"{provider} returned degenerated output: {integrity_error}")
            metadata.update(observe(provider, model, output_dir))
            (output_dir / "response.md").write_bytes(response.encode("utf-8"))
            metadata["status"] = "ok"
        except FileNotFoundError as error:
            metadata["error"] = f"Missing executable or file: {error.filename}"
        except subprocess.TimeoutExpired:
            metadata["error"] = f"{provider} timed out after {timeout} seconds"
        except (ValueError, OSError) as error:
            metadata["error"] = str(error)
    metadata["duration_seconds"] = round(time.monotonic() - started, 3)
    return metadata
