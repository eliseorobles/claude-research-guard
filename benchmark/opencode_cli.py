"""Keep the original study routes separate from new Research Guard models."""

from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/research-guard/scripts"))
import opencode_go
from opencode_go import HOST, MAX_OUTPUT_TOKENS, check_subscription, go_key, request


MODELS = {name: opencode_go.MODELS[name] for name in (
    "opencode-go/gpt-6-luna", "opencode-go/kimi-k3.1-pro", "opencode-go/qwen4-max"
)}


def parse_receipt(raw, model):
    if model not in MODELS:
        raise ValueError("Unsupported OpenCode Go benchmark model")
    return opencode_go.parse_receipt(raw, model)


def run_opencode(model: str, prompt: str, output_dir: Path, timeout: int) -> dict:
    if model not in MODELS:
        return {"provider": "opencode-go", "model": model, "status": "error", "duration_seconds": 0,
                "error": "Unsupported OpenCode Go benchmark model"}
    return opencode_go.run_opencode(model, prompt, output_dir, timeout)
