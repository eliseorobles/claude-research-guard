"""Run one text-only Go API request with the credential connected in OpenCode."""

import http.client
import json
import os
import time
import uuid
from decimal import Decimal, InvalidOperation
from pathlib import Path

from preserve import invalid_constant, unique_keys
from providers import check_text_integrity
from research_context import CREDENTIAL
from redact import hide_secrets


HOST = "opencode.ai"
DEEPSEEK_MODEL = "opencode-go/deepseek-v4.1-flash"
PRO_MODEL = "opencode-go/deepseek-v4-pro"
DEEPSEEK = (DEEPSEEK_MODEL, PRO_MODEL)
MODELS = {
    DEEPSEEK_MODEL: "deepseek/deepseek-v4.1-flash",
    PRO_MODEL: "deepseek/deepseek-v4-pro",
    "opencode-go/gpt-6-luna": "openai/gpt-6-luna",
    "opencode-go/kimi-k3.1-pro": "moonshotai/kimi-k3.1-pro",
    "opencode-go/qwen4-max": "alibaba/qwen4-max",
}
MAX_OUTPUT_TOKENS = 65536
MAX_RESPONSE_BYTES = 8 * 1024 * 1024


def _decode(raw):
    """Ambiguous billing fields are errors. Never echo raw account data."""
    try:
        return json.loads(raw, object_pairs_hook=unique_keys, parse_float=Decimal, parse_constant=invalid_constant)
    except (ValueError, TypeError, RecursionError, InvalidOperation):
        raise ValueError("OpenCode Go returned invalid JSON") from None


def go_key():
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    store = data / "opencode" / "auth.json"
    try:
        entry = _decode(store.read_bytes()).get("opencode-go")
    except (OSError, ValueError, AttributeError):
        entry = None
    key = entry.get("key") if isinstance(entry, dict) else None
    if (not isinstance(key, str) or not key or entry.get("type") != "api"
            or not all(33 <= ord(char) <= 126 for char in key)):
        raise ValueError("Connect OpenCode Go with /connect in OpenCode first.")
    return key


def request(method, path, key, deadline, payload=None, session=None):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("OpenCode Go deadline expired")
    # Use the service's fixed TLS origin. http.client does not follow redirects.
    connection = http.client.HTTPSConnection(HOST, timeout=remaining)
    headers = {"Authorization": "Bearer " + key, "Accept": "application/json",
               "User-Agent": "claude-research-guard"}
    body = None
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
        headers["x-opencode-session"] = session
    try:
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        if response.status in (401, 403):
            raise ValueError(f"OpenCode Go denied access (HTTP {response.status}). Check your Go subscription "
                             "and workspace permissions. Reconnect with /connect if needed.")
        if response.status == 429:
            raise ValueError("OpenCode Go rate limit reached. Check your usage before retrying.")
        if response.status != 200:
            raise ValueError(f"OpenCode {path} returned HTTP {response.status}")
        data = response.read(MAX_RESPONSE_BYTES + 1)
        if len(data) > MAX_RESPONSE_BYTES:
            raise ValueError("OpenCode Go response exceeded the 8 MiB limit")
        return data
    finally:
        connection.close()


def check_subscription(key, deadline):
    settings = _decode(request("GET", "/console/api/go/status", key, deadline))
    # Extra Usage is a server-side billing setting. Available quota by itself
    # does not prevent spillover to a workspace's balance.
    if not isinstance(settings, dict) or settings.get("error") or settings.get("useBalance") is not False:
        raise ValueError("OpenCode Go must confirm Extra Usage is off before dispatch. Check your Go billing settings.")
    quota = _decode(request("GET", "/inference/go/v1/usage", key, deadline))
    usage = quota.get("usage") if isinstance(quota, dict) and not quota.get("error") else None
    for period in ("rolling", "weekly", "monthly"):
        window = usage.get(period) if isinstance(usage, dict) else None
        if not isinstance(window, dict) or window.get("status") != "ok":
            raise ValueError(f"OpenCode Go {period} allowance is unavailable")


def parse_receipt(raw, model):
    if model not in MODELS:
        raise ValueError("Unsupported OpenCode Go model")
    result = _decode(raw)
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
    if source not in ("go", "go-plus", "go-teams") or type(cost) not in (Decimal, int) or cost != 0:
        raise ValueError("OpenCode Go did not report a zero-charge subscription receipt")
    choices = result.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError("Expected one OpenCode Go completion")
    choice = choices[0]
    message = choice.get("message")
    if choice.get("finish_reason") != "stop" or not isinstance(message, dict):
        raise ValueError("OpenCode Go did not finish the response")
    answer = message.get("content")
    if (not isinstance(answer, str) or not answer.strip() or message.get("role", "assistant") != "assistant"
            or message.get("tool_calls") not in (None, []) or message.get("function_call") is not None
            or message.get("refusal")):
        raise ValueError("OpenCode Go returned no complete text answer")
    integrity = check_text_integrity(answer)
    if integrity:
        raise ValueError(f"OpenCode Go returned unusable text: {integrity}")
    if model in DEEPSEEK:
        if any((ord(c) < 32 and c not in "\r\n\t") or 127 <= ord(c) <= 159 for c in answer):
            raise ValueError("OpenCode Go returned a terminal control character")
        if hide_secrets(answer)[1] or CREDENTIAL.search(answer):
            raise ValueError("The answer contained a possible credential and was withheld.")
    return answer, {"billing_source": source, "balance_cost_usd": int(cost),
                    "reported_model": result["model"]}


def _visible_receipt(answer, receipt):
    """Keep only the visible response and fields needed to verify the Go receipt offline."""
    return json.dumps({
        "model": receipt["reported_model"],
        "choices": [{"finish_reason": "stop", "message": {"content": answer}}],
        "usage": {"cost": receipt["balance_cost_usd"], "opencode": {"billing_source": receipt["billing_source"]}},
    }, ensure_ascii=False).encode("utf-8")


def run_opencode(model: str, prompt: str, output_dir: Path, timeout: int, *,
                 max_tokens: int = MAX_OUTPUT_TOKENS, effort=None) -> dict:
    """Export a Go report only after checking the billing policy and response receipt."""
    started = time.monotonic()
    result = {"provider": "opencode-go", "model": model, "status": "error"}
    try:
        if model not in MODELS or timeout <= 0:
            raise ValueError("Select a supported opencode-go model and a positive timeout")
        if type(max_tokens) is not int or not 1 <= max_tokens <= MAX_OUTPUT_TOKENS:
            raise ValueError(f"Choose a max_tokens value from 1 to {MAX_OUTPUT_TOKENS}")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Give OpenCode Go a question to answer.")
        if effort is not None and (model not in DEEPSEEK or effort not in ("high", "max")):
            raise ValueError("Choose high or max effort for DeepSeek.")
        key = go_key()
        deadline = started + timeout
        check_subscription(key, deadline)
        limit_field = "max_completion_tokens" if model == "opencode-go/gpt-6-luna" else "max_tokens"
        payload = {"model": model.split("/", 1)[1], "messages": [{"role": "user", "content": prompt}],
                   limit_field: max_tokens}
        if effort:
            payload["reasoning_effort"] = result["requested_effort"] = effort
        raw = request("POST", "/inference/go/openai/v1/chat/completions", key, deadline,
                      payload, "ses_" + uuid.uuid4().hex)
        log = Path(output_dir) / "stdout.json"
        if model not in DEEPSEEK:  # original benchmark archives include the raw response
            with log.open("xb") as stream:
                stream.write(raw)
        answer, receipt = parse_receipt(raw, model)
        encoded = answer.encode("utf-8")
        if model in DEEPSEEK:
            with log.open("xb") as stream:
                stream.write(_visible_receipt(answer, receipt))
        with (Path(output_dir) / "response.md").open("xb") as final:
            final.write(encoded)
        result.update(status="ok", **receipt)
    except TimeoutError:
        result["error"] = "OpenCode Go timed out. Check your connection and usage before retrying."
    except (OSError, http.client.HTTPException) as error:
        result["error"] = f"OpenCode Go request or file operation failed ({type(error).__name__})."
    except ValueError as error:
        result["error"] = str(error)
    result["duration_seconds"] = round(time.monotonic() - started, 3)
    return result
