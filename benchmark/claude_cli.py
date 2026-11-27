"""Run one benchmark turn through a signed-in, first-party Claude Code CLI."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import time


def run_claude(model: str, prompt: str, output_dir: Path, timeout: int) -> dict:
    """Keep the CLI's identifiers in scratch files and export only its answer."""
    if not model.startswith("claude-") or timeout <= 0:
        raise ValueError("Use a full Claude model ID and a positive timeout")
    started = time.monotonic()
    result = {"provider": "claude", "model": model, "status": "error", "exit_code": None}
    output_dir = Path(output_dir).resolve()
    # Preserve the OS login context. Omit API keys, provider switches and proxy credentials.
    host_vars = ("PATH", "HOME", "USER", "LOGNAME", "SHELL", "USERPROFILE", "APPDATA",
                 "LOCALAPPDATA", "SYSTEMROOT", "TMPDIR", "TMP", "TEMP", "LANG", "LC_ALL",
                 "CLAUDE_CONFIG_DIR", "XPC_FLAGS", "XPC_SERVICE_NAME", "__CF_USER_TEXT_ENCODING")
    env = {key: os.environ[key] for key in host_vars if key in os.environ}
    cli = ["claude", "--safe-mode", "--restricted"]
    with tempfile.TemporaryDirectory(prefix="research-guard-claude-") as workspace:
        try:
            auth = subprocess.run(cli + ["auth", "status", "--json"], cwd=workspace, env=env,
                                  stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)
            if auth.returncode:
                raise ValueError("Claude subscription login unavailable")
            status = json.loads(auth.stdout)
            if not (status.get("loggedIn") is True and status.get("authMethod") == "claude.ai"
                    and status.get("apiProvider") == "firstParty" and status.get("subscriptionType")):
                raise ValueError("A signed-in first-party Claude subscription is required")
            command = cli + ["--print", "--model", model, "--output-format", "json", "--tools", "",
                             "--strict-mcp-config", "--no-session-persistence", "--no-chrome",
                             "--disable-slash-commands", "--permission-mode", "dontAsk",
                             "--permission-prompts", "none"]
            raw = output_dir / "stdout.json"
            with raw.open("xb") as stdout, (output_dir / "stderr.log").open("xb") as stderr:
                process = subprocess.run(command, cwd=workspace, env=env, input=prompt.encode(),
                                         stdout=stdout, stderr=stderr, timeout=timeout)
            result["exit_code"] = process.returncode
            payload = json.loads(raw.read_bytes())
            if not isinstance(payload, dict):
                raise ValueError("Expected a Claude result object")
            if process.returncode or payload.get("is_error") is not False:
                hint = str(payload.get("result", "")).lower()
                if payload.get("api_error_status") == 429 or "limit" in hint or "quota" in hint:
                    raise ValueError("Claude subscription usage limit reached")
                raise ValueError("Claude request failed; inspect the private CLI output")
            if (payload.get("type") != "result" or payload.get("subtype") != "success"
                    or payload.get("num_turns") != 1 or payload.get("permission_denials")):
                raise ValueError("Claude did not complete one uninterrupted turn")
            models = payload.get("modelUsage")
            if not isinstance(models, dict) or set(models) != {model}:
                raise ValueError("Claude usage did not match the requested model")
            answer = payload.get("result")
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Claude returned an empty answer")
            with (output_dir / "response.md").open("xb") as output:
                output.write(answer.encode("utf-8"))
            result.update(status="ok", reported_model=model)
        except subprocess.TimeoutExpired:
            result["error"] = f"Claude timed out after {timeout} seconds"
        except (ValueError, OSError) as exc:
            result["error"] = str(exc)
    result["duration_seconds"] = round(time.monotonic() - started, 3)
    return result
