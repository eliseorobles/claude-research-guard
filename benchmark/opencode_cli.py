"""Run one text-only Go API request with the credential connected in OpenCode."""

import http.client
import json
import os
import time
import uuid
from pathlib import Path


HOST = "opencode.ai"
MODELS = {
    "opencode-go/gpt-6-luna": "openai/gpt-6-luna",
    "opencode-go/kimi-k3.1-pro": "moonshotai/kimi-k3.1-pro",
    "opencode-go/qwen4-max": "alibaba/qwen4-max",
}
MAX_OUTPUT_TOKENS = 65536


def go_key():
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    store = data / "opencode" / "auth.json"
    try:
        entry = json.loads(store.read_bytes()).get("opencode-go")
    except (OSError, ValueError, AttributeError):
        entry = None
    key = entry.get("key") if isinstance(entry, dict) else None
    if (not isinstance(key, str) or not key or entry.get("type") != "api"
            or not all(33 <= ord(char) <= 126 for char in key)):
        raise ValueError("Connect OpenCode Go in the OpenCode CLI first")
    return key


def request(method, path, key, deadline, payload=None, session=None):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("OpenCode Go deadline expired")
    # Use the service's fixed TLS origin. http.client does not follow redirects.
    connection = http.client.HTTPSConnection(HOST, timeout=remaining)
    headers = {"Authorization": "Bearer " + key, "Accept": "application/json",
               "User-Agent": "claude-research-guard/0.1 (document-edit benchmark)"}
    body = None
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
        headers["x-opencode-session"] = session
    try:
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"OpenCode {path} returned HTTP {response.status}")
        return response.read()
    finally:
        connection.close()


def check_subscription(key, deadline):
    settings = json.loads(request("GET", "/console/api/go/status", key, deadline))
    # Extra Usage is a server-side billing setting. Available quota by itself
    # does not prevent spillover to a workspace's balance.
    if not isinstance(settings, dict) or settings.get("useBalance") is not False:
        raise ValueError("OpenCode Go must confirm Extra Usage is off before dispatch")
    quota = json.loads(request("GET", "/inference/go/v1/usage", key, deadline))
    usage = quota.get("usage") if isinstance(quota, dict) else None
    for period in ("rolling", "weekly", "monthly"):
        window = usage.get(period) if isinstance(usage, dict) else None
        if not isinstance(window, dict) or window.get("status") != "ok":
            raise ValueError(f"OpenCode Go {period} allowance is unavailable")


def parse_receipt(raw, model):
    result = json.loads(raw)
    if not isinstance(result, dict) or result.get("error"):
        raise ValueError("OpenCode Go returned an error response")
    slug = model.split("/", 1)[1]
    if result.get("model") not in (slug, MODELS[model], model):
        raise ValueError("OpenCode Go did not confirm the requested model")
    usage = result.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    receipt = usage.get("opencode")
    source = receipt.get("billing_source") if isinstance(receipt, dict) else None
    cost = usage.get("cost")
    if source not in ("go", "go-plus", "go-teams") or type(cost) not in (float, int) or cost != 0:
        raise ValueError("OpenCode Go did not report a zero-charge subscription receipt")
    choices = result.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError("Expected one OpenCode Go completion")
    choice = choices[0]
    message = choice.get("message")
    if choice.get("finish_reason") != "stop" or not isinstance(message, dict):
        raise ValueError("OpenCode Go did not finish the response")
    answer = message.get("content")
    if not isinstance(answer, str) or not answer.strip() or message.get("tool_calls"):
        raise ValueError("OpenCode Go returned no complete text answer")
    return answer, {"billing_source": source, "balance_cost_usd": cost,
                    "reported_model": result["model"]}


def run_opencode(model: str, prompt: str, output_dir: Path, timeout: int) -> dict:
    """Export a Go report only after checking the billing policy and response receipt."""
    started = time.monotonic()
    result = {"provider": "opencode-go", "model": model, "status": "error"}
    try:
        if model not in MODELS or timeout <= 0:
            raise ValueError("Select a supported opencode-go model and a positive timeout")
        key = go_key()
        deadline = started + timeout
        check_subscription(key, deadline)
        limit_field = "max_completion_tokens" if model == "opencode-go/gpt-6-luna" else "max_tokens"
        raw = request("POST", "/inference/go/openai/v1/chat/completions", key, deadline,
                      {"model": model.split("/", 1)[1], "messages": [{"role": "user", "content": prompt}],
                       limit_field: MAX_OUTPUT_TOKENS}, "ses_" + uuid.uuid4().hex)
        with (Path(output_dir) / "stdout.json").open("xb") as log:
            log.write(raw)
        answer, receipt = parse_receipt(raw, model)
        with (Path(output_dir) / "response.md").open("xb") as final:
            final.write(answer.encode("utf-8"))
        result.update(status="ok", **receipt)
    except (OSError, ValueError, http.client.HTTPException) as error:
        result["error"] = str(error)
    result["duration_seconds"] = round(time.monotonic() - started, 3)
    return result
