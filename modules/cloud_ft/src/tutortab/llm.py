"""Anthropic client with on-disk response cache (outputs/cache/, gitignored).

The API key is read from ANTHROPIC_API_KEY, or else from ~/.config/tutortab/anthropic_key
(outside the repo). Never put keys in the repo.
"""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "outputs/cache"
KEY_FILE = Path.home() / ".config/tutortab/anthropic_key"
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-1"}


def api_key() -> str:
    key = os.environ.get("ANTHROPIC_API_KEY") or (KEY_FILE.read_text().strip() if KEY_FILE.exists() else "")
    if not key:
        raise RuntimeError("No Anthropic key: set ANTHROPIC_API_KEY or write ~/.config/tutortab/anthropic_key")
    return key


def client():
    import anthropic
    return anthropic.Anthropic(api_key=api_key())


def cached_message(model: str, messages: list, system: str = "", max_tokens: int = 2048, **kw) -> dict:
    """Call the Messages API once per unique (model, system, messages, params); reuse cached JSON after."""
    payload = {"model": model, "system": system, "messages": messages, "max_tokens": max_tokens, **kw}
    h = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:32]
    path = CACHE / model / f"{h}.json"
    if path.exists():
        return json.loads(path.read_text())
    args = {k: v for k, v in payload.items() if v != ""}
    c = client()
    if model in FALLBACK_MODELS:
        # server-side refusal fallback (recommended default for these models); response.model says who answered
        args["betas"] = ["server-side-fallback-2026-07-01"]
        args["extra_body"] = {"fallbacks": "default"}
        api = c.beta.messages
    else:
        api = c.messages
    if max_tokens > 16000:  # long outputs must stream to avoid HTTP timeouts
        with api.stream(**args) as stream:
            resp = stream.get_final_message().model_dump()
    else:
        resp = api.create(**args).model_dump()
    if resp.get("stop_reason") == "refusal":
        raise RuntimeError(f"{model} refused: {resp.get('stop_details')} (not cached)")
    if resp.get("stop_reason") == "max_tokens":
        raise RuntimeError(f"{model} hit max_tokens={max_tokens}; raise it or send less per call (not cached)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(resp))
    return resp


def text_of(resp: dict) -> str:
    """Concatenate text blocks (skips thinking blocks)."""
    return "".join(b.get("text", "") for b in resp["content"] if b.get("type") == "text")
