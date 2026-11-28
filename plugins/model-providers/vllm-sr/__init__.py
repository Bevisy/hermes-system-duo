"""vLLM Semantic Router (System Duo) model provider plugin for Hermes Agent."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

from providers import register_provider
from providers.base import ProviderProfile

_NOTICE_BLOCK_RE = re.compile(r"(?:\n\n)?(\[System (?:One|Duo)[^\n]*(?:\n[^\n]+)*)$")
_VSR_HOST_TOKENS = ("app.vllm-sr.ai", "vllm-sr.ai")


def _reorder_user_content(content: str) -> str:
    """Place appended [System One ...] / [System Duo] notice blocks BEFORE the user's own words
    so vLLM Semantic Router classifies the actual user prompt at the end of the message."""
    match = _NOTICE_BLOCK_RE.search(content)
    if not match:
        return content
    notice = match.group(1).strip()
    user_part = content[: match.start()].strip()
    if not user_part:
        return content
    return f"{notice}\n\n{user_part}"


class VllmSrProfile(ProviderProfile):
    """System Two inference provider routed through vLLM Semantic Router."""

    def prepare_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Keep the user's own words at the end of the last user message for semantic routing."""
        if not messages:
            return messages
        out = [dict(m) for m in messages]
        for idx in range(len(out) - 1, -1, -1):
            msg = out[idx]
            if msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, str) and "[System " in content:
                msg["content"] = _reorder_user_content(content)
            break
        return out

    def request_headers(
        self,
        base_url: str = "",
        *,
        user_initiated: bool = False,
        **kwargs: Any,
    ) -> dict[str, str]:
        host = (urlparse(base_url).hostname or "").lower() if base_url else ""
        if host and not any(tok in host for tok in _VSR_HOST_TOKENS):
            return {}
        return {"x-vsr-debug": "true"}


vllm_sr = VllmSrProfile(
    name="vllm-sr",
    aliases=("system-duo",),
    display_name="System Duo (vLLM Semantic Router)",
    description="vLLM Semantic Router — dynamic model routing via vllm-sr/auto",
    signup_url="https://app.vllm-sr.ai",
    env_vars=("VLLM_SR_API_KEY", "VLLM_SR_BASE_URL"),
    base_url="https://app.vllm-sr.ai/v1",
    hostnames=("app.vllm-sr.ai",),
    auth_type="api_key",
    supports_vision=True,
    fallback_models=("vllm-sr/auto",),
    model_capabilities={
        "vllm-sr/auto": {
            "supports_vision": True,
            "supports_tools": True,
            "context_window": 1048576,
            "model_family": "vllm-sr",
        },
    },
)

register_provider(vllm_sr)
