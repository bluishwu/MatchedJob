"""Thin, optional DeepSeek wrapper (no third-party SDK).

Calls the DeepSeek chat-completions REST API directly with urllib. Reads the key
from the environment or a gitignored `.env` at the repo root. If no key is set,
every function returns None so callers fall back to the deterministic path.
Never raises to the app.

Note: deepseek-v4-flash is a *thinking* model — reasoning tokens are spent before
the final answer, so we pass generous max_tokens (a tiny budget yields empty
content). On any failure we return None and the app degrades gracefully.

.env example (not committed):
    DEEPSEEK_API_KEY=sk-...
    DEEPSEEK_MODEL=deepseek-v4-flash
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path

DEFAULT_MODEL = "deepseek-v4-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com"


def flash_model() -> str:
    """The fast model id (overridable via DEEPSEEK_MODEL_FLASH / DEEPSEEK_MODEL)."""
    return os.environ.get("DEEPSEEK_MODEL_FLASH") or os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL)


def pro_model() -> str:
    """The stronger model id (overridable via DEEPSEEK_MODEL_PRO)."""
    return os.environ.get("DEEPSEEK_MODEL_PRO", "deepseek-v4-pro")


def _load_dotenv():
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()


# Captures the most recent LLM call (for the UI debug panel).
_LAST: dict = {}


def last_call() -> dict:
    return dict(_LAST)


def _key() -> str | None:
    return os.environ.get("DEEPSEEK_API_KEY")


def available() -> bool:
    return bool(_key())


def provider_name() -> str:
    return "deepseek" if _key() else "none"


def complete(prompt: str, system: str = "", max_tokens: int = 4000,
             temperature: float = 0.3, model: str | None = None,
             thinking: bool | None = None) -> str | None:
    key = _key()
    if not key:
        return None
    base = os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    model = model or os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL)
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "messages": [
            {"role": "system", "content": system or "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ],
    }
    # Resolve thinking: explicit arg wins, else the DEEPSEEK_THINKING env (default
    # disabled). The v4 thinking mode defaults to ENABLED, so we only send the field
    # when disabling — reasoning tokens otherwise eat the budget and answers come
    # back empty.
    think = thinking
    if think is None:
        think = os.environ.get("DEEPSEEK_THINKING", "disabled").lower() == "enabled"
    if not think:
        payload["thinking"] = {"type": "disabled"}
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        base + "/chat/completions", data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
    )
    _LAST.clear()
    _LAST.update({"model": model, "system": system, "prompt": prompt,
                  "max_tokens": max_tokens, "raw_output": "", "error": None})
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = (data["choices"][0]["message"].get("content") or "").strip()
        _LAST["raw_output"] = content
        return content or None
    except Exception as exc:  # any failure -> deterministic fallback
        _LAST["error"] = str(exc)
        return None


def complete_json(prompt: str, system: str = "", **kwargs) -> dict | None:
    text = complete(prompt, system=system, **kwargs)
    if not text:
        return None
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except Exception:
        return None
