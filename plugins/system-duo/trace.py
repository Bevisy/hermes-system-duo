"""Redacted append-only JSONL trace logger stored in Hermes plugin_data_dir."""

from __future__ import annotations

import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

_SECRET_PATTERNS = [
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)"), "[redacted]"),
    (re.compile(r"(?i)(authorization|x-api-key|api-key|cookie|set-cookie)(\s*[:=]\s*['\"]?)[^\r\n'\"]+"), r"\1\2[redacted]"),
    (re.compile(r"(?:sk-[A-Za-z0-9_-]{15,}|gh[pousr]_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})"), "[redacted]"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1[redacted]"),
]


def clip(text: Any, limit: int) -> str:
    val = "" if text is None else str(text)
    return val if len(val) <= limit else f"{val[:limit]}… (+{len(val) - limit} chars)"


def scrub_text(text: str, host_redact: Callable[[str], str] | None = None) -> str:
    out = host_redact(text) if host_redact else text
    for pattern, repl in _SECRET_PATTERNS:
        out = pattern.sub(repl, out)
    return out


def _scrub_obj(obj: Any, host_redact: Callable[[str], str] | None) -> Any:
    if isinstance(obj, str):
        return scrub_text(obj, host_redact)
    if isinstance(obj, list):
        return [_scrub_obj(v, host_redact) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _scrub_obj(v, host_redact) for k, v in obj.items()}
    return obj


class TraceLogger:
    """Thread-safe owner-only JSONL trace writer."""

    def __init__(self, path: Path | None, host_redact: Callable[[str], str] | None = None):
        self.path = path
        self._host_redact = host_redact
        self._lock = threading.Lock()

    @classmethod
    def for_plugin(cls, ctx: Any, enabled: bool = True) -> "TraceLogger":
        if not enabled:
            return cls(None)
        host_redact = (lambda s: ctx.redact_text(s, force=True)) if (ctx and hasattr(ctx, "redact_text")) else None
        try:
            from plugins.plugin_storage import plugin_data_dir
            trace_path = plugin_data_dir("system-duo") / "trace.jsonl"
        except Exception:
            trace_path = None
        return cls(trace_path, host_redact=host_redact)

    def write(self, entry: dict[str, Any]) -> None:
        if self.path is None:
            return
        record = {"t": datetime.now(timezone.utc).isoformat(), **entry}
        try:
            line = json.dumps(_scrub_obj(record, self._host_redact), ensure_ascii=False)
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(str(self.path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                try:
                    os.write(fd, (line + "\n").encode("utf-8"))
                finally:
                    os.close(fd)
        except Exception:
            # Trace writes must never fail an agent step.
            pass

    def tail(self, n: int = 10) -> list[dict[str, Any]]:
        if self.path is None or not self.path.is_file():
            return []
        try:
            lines = self.path.read_text(encoding="utf-8", errors="replace").splitlines()
            out: list[dict[str, Any]] = []
            for raw in lines[-max(1, n) :]:
                try:
                    out.append(json.loads(raw))
                except Exception:
                    pass
            return out
        except Exception:
            return []
