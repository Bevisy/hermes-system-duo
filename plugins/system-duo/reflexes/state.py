"""Thread-safe per-conversation state tracked across Hermes hooks."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ConversationState:
    key: str
    user: str = ""
    calls: list[dict[str, Any]] = field(default_factory=list)
    reads: list[dict[str, Any]] = field(default_factory=list)
    triage: dict[str, Any] | None = None
    steers: int = 0
    last_turn_id: str = ""


class ConversationStateStore:
    def __init__(self, max_conversations: int = 256):
        self._lock = threading.Lock()
        self._states: dict[str, ConversationState] = {}
        self._aliases: dict[str, str] = {}
        self._max = max_conversations

    def key_from_kwargs(self, kwargs: dict[str, Any]) -> str:
        conv_id = kwargs.get("conversation_id")
        sess_id = kwargs.get("session_id")
        task_id = kwargs.get("task_id")
        conv = conv_id.strip() if isinstance(conv_id, str) and conv_id.strip() else ""
        sess = sess_id.strip() if isinstance(sess_id, str) and sess_id.strip() else ""
        task = task_id.strip() if isinstance(task_id, str) and task_id.strip() else ""

        with self._lock:
            if conv:
                if sess:
                    self._aliases[sess] = conv
                if task:
                    self._aliases[task] = conv
                return conv
            if sess:
                return self._aliases.get(sess, sess)
            if task:
                return self._aliases.get(task, task)
        return "default"

    def get(self, key: str) -> ConversationState:
        with self._lock:
            st = self._states.get(key)
            if st is None:
                if len(self._states) >= self._max:
                    oldest = next(iter(self._states))
                    self._states.pop(oldest, None)
                st = ConversationState(key=key)
                self._states[key] = st
            return st

    def on_user_turn(self, key: str, user_message: str, turn_id: str = "") -> ConversationState:
        with self._lock:
            st = self._states.get(key)
            if st is None:
                st = ConversationState(key=key)
                self._states[key] = st
            st.user = user_message or ""
            st.calls = []
            st.reads = []
            st.steers = 0
            st.last_turn_id = turn_id or ""
            return st

    def record_tool_result(self, key: str, tool_name: str, brief: str, text: str, ok: bool) -> None:
        with self._lock:
            st = self._states.get(key)
            if st is None:
                st = ConversationState(key=key)
                self._states[key] = st
            st.calls.append({"tool": tool_name, "brief": brief, "ok": ok})
            if len(st.calls) > 60:
                st.calls = st.calls[-60:]
            if text:
                st.reads.append({"tool": tool_name, "brief": brief, "text": text[:6000]})
                if len(st.reads) > 12:
                    st.reads.pop(0)

    def drop(self, key: str) -> None:
        with self._lock:
            self._states.pop(key, None)
