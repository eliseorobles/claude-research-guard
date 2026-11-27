"""Route study calls through existing subscriptions with zero-extra-spend preflights."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from decimal import Decimal, InvalidOperation
from threading import Timer


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark"))
sys.path.insert(0, str(ROOT / "skills/research-guard/scripts"))
from claude_cli import run_claude
from opencode_cli import run_opencode
from providers import run_provider


class BillingUnverified(ValueError):
    """A verified included-usage route is required before the prompt can be sent."""


def _attested(variable, requirement):
    if os.environ.get(variable) != "confirmed":
        raise BillingUnverified(
            f"{requirement} After checking the active account, set {variable}=confirmed "
            "for this run only."
        )


def _reject_overrides(keys):
    if any(os.environ.get(key) for key in keys):
        raise BillingUnverified("Remove custom authentication or endpoint overrides before this run.")


def _codex_limits(timeout):
    """Read current account and credits via the CLI. Never start a model turn."""
    with subprocess.Popen(["codex", "app-server", "--listen", "stdio://"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          text=True, encoding="utf-8") as proc:
        deadline = Timer(min(timeout, 15), proc.kill)
        deadline.daemon = True
        deadline.start()
        try:
            def request(number, method, params):
                proc.stdin.write(json.dumps({"id": number, "method": method, "params": params}) + "\n")
                proc.stdin.flush()
                for line in proc.stdout:
                    answer = json.loads(line)
                    if isinstance(answer, dict) and answer.get("id") == number:
                        if not isinstance(answer.get("result"), dict):
                            break
                        return answer["result"]
                raise BillingUnverified("Codex could not verify its active subscription and credit balance.")

            request(1, "initialize", {"clientInfo": {"name": "study-usage-read", "version": "1"}})
            proc.stdin.write('{"method":"initialized"}\n')
            proc.stdin.flush()
            auth = request(2, "account/read", {"refreshToken": False}).get("account") or {}
            if not isinstance(auth, dict) or auth.get("type") != "chatgpt":
                raise BillingUnverified("Codex must be signed in to ChatGPT.")
            return request(3, "account/rateLimits/read", {}).get("rateLimits") or {}
        finally:
            deadline.cancel()
            proc.kill()


def _codex_included(timeout):
    _attested("DELEGATE52_CODEX_INCLUDED_ONLY", "Confirm automatic credit reload is OFF in ChatGPT Settings → Usage.")
    _reject_overrides(("OPENAI_BASE_URL", "CODEX_API_BASE_URL", "CHATGPT_BASE_URL", "CODEX_ACCESS_TOKEN"))
    limits = _codex_limits(timeout)
    if not isinstance(limits, dict):
        raise BillingUnverified("Codex returned an unrecognized allowance report.")
    credits = limits.get("credits") or {}
    try:
        zero_balance = isinstance(credits, dict) and Decimal(str(credits.get("balance"))) == 0
    except InvalidOperation:
        zero_balance = False
    if (limits.get("planType") not in ("plus", "pro", "promax", "prolite")
            or not zero_balance or credits.get("unlimited") is not False or credits.get("hasCredits") is not False):
        raise BillingUnverified("Codex requires a supported personal plan with a verified zero credit balance.")
    windows = [limits[key] for key in ("primary", "secondary") if limits.get(key)]
    if not windows or limits.get("rateLimitReachedType") or limits.get("spendControlReached"):
        raise BillingUnverified("Codex included quota is exhausted or cannot be verified.")
    if any(not isinstance(w, dict) or type(w.get("usedPercent")) not in (int, float)
           or not 0 <= w["usedPercent"] < 100 for w in windows):
        raise BillingUnverified("Codex reported an invalid or exhausted quota window.")


def _agy_included():
    # Consumer credits can be blocked per request. Enterprise/ADC billing follows
    # different rules, so also verify which account setup this CLI is using.
    _reject_overrides(("AGY_ADC_AUTH", "GOOGLE_APPLICATION_CREDENTIALS", "GOOGLE_CLOUD_PROJECT",
                       "GOOGLE_CLOUD_QUOTA_PROJECT", "GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_GEMINI_BASE_URL"))
    data = Path.home() / ".gemini"
    for path in (data / "config/config.json", data / "antigravity-cli/settings.json"):
        if path.exists():
            settings = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(settings, dict) or settings.get("gcp") or settings.get("modelProvider"):
                raise BillingUnverified("Antigravity has a cloud project or a custom model provider configured.")
    onboarding = data / "antigravity-cli/cache/onboarding.json"
    state = json.loads(onboarding.read_text(encoding="utf-8")) if onboarding.exists() else {}
    if (not isinstance(state, dict) or state.get("consumerOnboardingComplete") is not True
            or state.get("enterpriseOnboardingComplete") is not False):
        _attested("DELEGATE52_AGY_PERSONAL", "Confirm the active Antigravity sign-in is personal Google OAuth.")


def edit(provider, model, prompt, out_dir, timeout):
    """Return provider metadata, writing the verified answer to out_dir/response.md on success."""
    if timeout <= 0:
        raise ValueError("Timeout must be positive")
    out_dir = Path(out_dir)
    try:
        if provider == "claude":
            _attested("DELEGATE52_CLAUDE_INCLUDED_ONLY",
                      "Confirm Usage credits (extra usage) are OFF in the active Claude account's Settings → Usage.")
            return run_claude(model, prompt, out_dir, timeout)
        if provider == "codex":
            _codex_included(timeout)
            return run_provider(provider, model, prompt, out_dir, timeout)
        if provider == "agy":
            _agy_included()
            return run_provider(provider, model, prompt, out_dir, timeout)
        if provider in ("go", "opencode-go"):
            return run_opencode(model, prompt, out_dir, timeout)
        raise ValueError(f"Unsupported subscription provider: {provider}")
    except (BillingUnverified, OSError, json.JSONDecodeError) as exc:
        return {"provider": provider, "model": model, "status": "error", "exit_code": None,
                "error": str(exc)}
