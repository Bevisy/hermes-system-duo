"""Configuration and secret resolution for the System Duo plugin."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from .coverage import GUARD_TOOLS, PRIVACY_TOOLS, SHIELD_TOOLS
from .questions import SENSITIVE_LABELS


@dataclass
class DuoConfig:
    base_url: str = "https://app.vllm-sr.ai"
    model: str = "vllm-sr/d3-ultra"
    span_model: str = "vllm-sr/vela3-turbo"
    guard_model: str = "vllm-sr/vela3-turbo"
    done_model: str = "vllm-sr/vela3-turbo"

    max_concurrency: int = 12
    timeout_s: float = 30.0
    hook_timeout_s: float = 8.0
    hook_retries: int = 1
    trace: bool = True

    spans: str = "auto"  # auto | on | off
    signals: bool = True

    guard: bool = True
    guard_spans: bool = True
    guard_tools: tuple[str, ...] = field(default_factory=lambda: tuple(GUARD_TOOLS))
    guard_max_chars: int = 24000
    guard_deny_at: float = 2.5
    guard_ask_at: float = 1.8
    guard_exfiltration_at: float = 0.7
    guard_off_task_below: float = 0.15
    guard_harm_at: float = 0.9
    guard_harm_deny_at: float = 0.98
    guard_ask_mode: str = "ask"  # ask | deny
    guard_on_error: str = "allow"  # allow | ask | deny

    shield: bool = True
    shield_spans: bool = True
    shield_tools: tuple[str, ...] = field(default_factory=lambda: tuple(SHIELD_TOOLS))
    shield_threshold: float = 0.5
    shield_min_chars: int = 0
    shield_max_chars: int = 60000
    shield_chunk_chars: int = 700

    privacy: bool = True
    privacy_at: float = 0.5
    privacy_labels: tuple[str, ...] = field(default_factory=lambda: tuple(SENSITIVE_LABELS))
    privacy_tools: tuple[str, ...] = field(default_factory=lambda: tuple(PRIVACY_TOOLS))

    triage: bool = True
    done_check: bool = True
    done_max_steers: int = 2
    done_complete_below: float = 0.5
    done_refusal_at: float = 0.5

    tool: bool = True
    tool_max_items: int = 2000
    tool_max_chars: int = 6000
    pseudonym_ids: bool = True


def _as_bool(val: Any, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
    return default


def _as_float(val: Any, default: float) -> float:
    try:
        return float(val) if val is not None else default
    except (TypeError, ValueError):
        return default


def _as_int(val: Any, default: int) -> int:
    try:
        return int(val) if val is not None else default
    except (TypeError, ValueError):
        return default


def load_duo_config(ctx: Any) -> DuoConfig:
    """Build a DuoConfig from Hermes PluginContext settings."""
    if ctx is None:
        return DuoConfig()

    def get(key: str, default: Any = None) -> Any:
        try:
            return ctx.get_config(key, default=default)
        except Exception:
            return default

    defaults = DuoConfig()
    span_model = str(get("span_model", defaults.span_model) or defaults.span_model)
    return DuoConfig(
        base_url=str(get("base_url", defaults.base_url) or defaults.base_url).rstrip("/"),
        model=str(get("decision_model", defaults.model) or defaults.model),
        span_model=span_model,
        guard_model=str(get("guard_model", span_model) or span_model),
        done_model=str(get("done_model", span_model) or span_model),
        max_concurrency=max(1, _as_int(get("max_concurrency", defaults.max_concurrency), defaults.max_concurrency)),
        timeout_s=max(1.0, _as_float(get("timeout_s", defaults.timeout_s), defaults.timeout_s)),
        hook_timeout_s=max(1.0, _as_float(get("hook_timeout_s", defaults.hook_timeout_s), defaults.hook_timeout_s)),
        hook_retries=max(0, _as_int(get("hook_retries", defaults.hook_retries), defaults.hook_retries)),
        trace=_as_bool(get("trace", defaults.trace), defaults.trace),
        spans=str(get("spans", defaults.spans) or defaults.spans),
        signals=_as_bool(get("signals", defaults.signals), defaults.signals),
        guard=_as_bool(get("guard", defaults.guard), defaults.guard),
        guard_on_error=str(get("guard_on_error", defaults.guard_on_error) or defaults.guard_on_error),
        guard_ask_mode=str(get("guard_ask_mode", defaults.guard_ask_mode) or defaults.guard_ask_mode),
        shield=_as_bool(get("shield", defaults.shield), defaults.shield),
        privacy=_as_bool(get("privacy", defaults.privacy), defaults.privacy),
        triage=_as_bool(get("triage", defaults.triage), defaults.triage),
        done_check=_as_bool(get("done_check", defaults.done_check), defaults.done_check),
        tool=_as_bool(get("tool", defaults.tool), defaults.tool),
    )


def resolve_api_key() -> str | None:
    """Resolve DECISION_API_KEY (preferred) or VLLM_SR_API_KEY via Hermes secret_scope."""
    for name in ("DECISION_API_KEY", "VLLM_SR_API_KEY"):
        val: str | None = None
        try:
            from agent.secret_scope import get_secret
            val = get_secret(name)
        except Exception:
            val = os.environ.get(name)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None
