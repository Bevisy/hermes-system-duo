"""`llm_request` middleware for System Two (vLLM Semantic Router) session stickiness and trace headers."""

from __future__ import annotations

import re
from typing import Any

from ..config import DuoConfig

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,199}$")


def make_llm_request_middleware(config: DuoConfig):
    """Attach `x-session-id`, `x-conversation-id`, and `x-vsr-debug` ONLY on `vllm-sr` provider calls."""

    def on_llm_request(request: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any] | None:
        if not isinstance(request, dict):
            return None
        provider = str(kwargs.get("provider") or "").strip().lower()
        model = str(request.get("model") or "").strip().lower()
        if provider not in ("vllm-sr", "system-duo") and not model.startswith("vllm-sr/"):
            return None

        session_id = str(kwargs.get("conversation_id") or kwargs.get("session_id") or "").strip()
        extra_headers = dict(request.get("extra_headers") or {})
        changed = False

        if session_id and _SESSION_ID_RE.match(session_id):
            if "x-session-id" not in extra_headers:
                extra_headers["x-session-id"] = session_id
                changed = True
            if "x-conversation-id" not in extra_headers:
                extra_headers["x-conversation-id"] = session_id
                changed = True

        if "x-vsr-debug" not in extra_headers:
            extra_headers["x-vsr-debug"] = "true"
            changed = True

        if not changed:
            return None

        updated = dict(request)
        updated["extra_headers"] = extra_headers
        return {"request": updated, "source": "system-duo", "reason": "vllm-sr session stickiness headers"}

    return on_llm_request
