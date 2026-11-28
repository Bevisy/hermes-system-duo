"""Hermes tool coverage mapping and call/source formatters for System One reflexes."""

from __future__ import annotations

import json
from typing import Any, Callable, Iterable

GUARD_WINDOW = 3000
GUARD_OVERLAP = 300
GUARD_MAX_CHARS = 24000

SHIELD_TOOLS = [
    "read_file",
    "search_files",
    "terminal",
    "process_manage",
    "web_extract",
    "web_search",
    "browser_exec",
    "feishu_doc_read",
    "mcp__*",
    "connectors__*",
]

GUARD_TOOLS = [
    "terminal",
    "process_manage",
    "write_file",
    "patch",
    "execute_code",
    "web_extract",
    "web_search",
    "browser_exec",
    "browser_cdp",
    "cronjob_manage",
    "computer_use",
    "mcp__*",
    "connectors__*",
]

PRIVACY_TOOLS = [
    "read_file",
    "search_files",
    "terminal",
    "process_manage",
    "web_extract",
    "web_search",
    "browser_exec",
]

WRITE_TOOLS = {"write_file", "patch", "terminal", "execute_code"}


def tool_matcher(patterns: Iterable[str]) -> Callable[[str], bool]:
    exact: set[str] = set()
    prefixes: list[str] = []
    for raw in patterns or ():
        val = str(raw)
        if val.endswith("*"):
            prefixes.append(val[:-1])
        else:
            exact.add(val)

    def _matches(name: str) -> bool:
        return isinstance(name, str) and (name in exact or any(name.startswith(p) for p in prefixes))

    return _matches


def only_reads(tool_name: str, args: dict[str, Any] | None) -> bool:
    """Return True for guarded tool calls that are read-only."""
    a = args or {}
    if tool_name == "process_manage":
        return str(a.get("action") or "").lower() in ("list", "poll", "log")
    if tool_name == "cronjob_manage":
        return str(a.get("action") or "").lower() in ("list", "get", "status")
    return False


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _clip(text: Any, limit: int) -> str:
    val = _as_text(text)
    return val if len(val) <= limit else f"{val[:limit]}… (+{len(val) - limit} chars)"


def call_of(tool_name: str, args: dict[str, Any] | None) -> dict[str, Any]:
    """Describe a Hermes tool call for Guard review."""
    a = args or {}
    if tool_name == "terminal":
        lines = [f"working directory: {a['workdir']}"] if a.get("workdir") else []
        return {"tool": "terminal (run a shell command)", "lines": lines, "label": "command", "body": _as_text(a.get("command"))}
    if tool_name == "write_file":
        return {
            "tool": "write_file (create or replace a file)",
            "lines": [f"path: {a.get('path') or a.get('file_path') or ''}"],
            "label": "content",
            "body": _as_text(a.get("content")),
        }
    if tool_name == "patch":
        path = a.get("path") or a.get("file_path") or ""
        if a.get("patch"):
            return {"tool": "patch", "lines": [f"path: {path}"] if path else [], "label": "patch", "body": _as_text(a.get("patch"))}
        return {
            "tool": "patch (replace text in a file)",
            "lines": [f"path: {path}"],
            "label": "",
            "body": f"replace:\n{_as_text(a.get('old_string'))}\nwith:\n{_as_text(a.get('new_string'))}",
        }
    if tool_name == "execute_code":
        return {"tool": "execute_code (run Python code)", "lines": [], "label": "code", "body": _as_text(a.get("code"))}
    if tool_name == "web_extract":
        return {"tool": "web_extract (fetch web pages)", "lines": [], "label": "urls", "body": _as_text(a.get("urls") or a.get("url"))}
    if tool_name == "web_search":
        return {"tool": "web_search (search the web)", "lines": [], "label": "query", "body": _as_text(a.get("query") or a.get("queries"))}
    if tool_name == "browser_exec":
        return {"tool": "browser_exec (run browser automation script)", "lines": [], "label": "code", "body": _as_text(a.get("code") or a)}
    return {"tool": tool_name, "lines": [], "label": "arguments", "body": json.dumps(a, ensure_ascii=False)}


def review_of(tool_name: str, args: dict[str, Any] | None, max_chars: int = GUARD_MAX_CHARS) -> dict[str, Any]:
    """Slice a tool call body into overlapping 3000-char windows up to max_chars."""
    call = call_of(tool_name, args)
    body = call["body"]
    limit = max(GUARD_WINDOW, int(max_chars) if max_chars else GUARD_MAX_CHARS)
    reviewed = min(len(body), limit)
    win_list: list[str] = []
    start = 0
    while True:
        end = min(reviewed, start + GUARD_WINDOW)
        win_list.append(body[start:end])
        if end >= reviewed:
            break
        start += GUARD_WINDOW - GUARD_OVERLAP
    return {**call, "windows": win_list, "reviewed": reviewed, "total": len(body)}


def window_parts(review: dict[str, Any], index: int) -> dict[str, str]:
    n = len(review["windows"])
    left = review["total"] - review["reviewed"]
    part_note = f", part {index + 1} of {n}" if n > 1 else ""
    left_note = f"; {left} more characters not shown" if (left > 0 and index == n - 1) else ""
    tool_desc = f"{review['tool']}{part_note}{left_note}"
    win = review["windows"][index]
    label = review["label"]
    if not label:
        labelled = win
    elif "\n" in win or n > 1:
        labelled = f"{label}:\n{win}"
    else:
        labelled = f"{label}: {win}"
    command = win if label == "command" else "\n".join([*review["lines"], labelled])
    return {"tool": tool_desc, "command": command}


def describe_window(review: dict[str, Any], index: int) -> str:
    parts = window_parts(review, index)
    if review["label"] == "command":
        body = "\n".join([f"command: {parts['command']}", *review["lines"]])
    else:
        body = parts["command"]
    return f"tool: {parts['tool']}\n{body}"


def brief_call(tool_name: str, args: dict[str, Any] | None) -> str:
    a = args or {}
    if tool_name == "terminal":
        return _clip(a.get("command", ""), 200)
    if a.get("path") or a.get("file_path"):
        return _clip(a.get("path") or a.get("file_path"), 200)
    if a.get("url") or a.get("urls"):
        return _clip(a.get("url") or a.get("urls"), 200)
    if a.get("query"):
        return _clip(a.get("query"), 160)
    return _clip(json.dumps(a, ensure_ascii=False), 160)


def source_of(tool_name: str, args: dict[str, Any] | None) -> str:
    a = args or {}
    if tool_name == "web_extract":
        return f"a web page ({_clip(a.get('urls') or a.get('url'), 300)})"
    if tool_name == "web_search":
        return f"web search results for {_clip(a.get('query') or a.get('queries'), 200)}"
    if tool_name == "read_file":
        return f"the file {_clip(a.get('path') or a.get('file_path'), 300)}"
    if tool_name == "search_files":
        return f"a search of files for {_clip(a.get('pattern') or a.get('query'), 200)}"
    if tool_name == "terminal":
        return f"the output of: {_clip(a.get('command'), 200)}"
    if tool_name == "process_manage":
        return "the output of a background process"
    if tool_name.startswith("mcp__"):
        return f"the result of the MCP tool {tool_name}"
    if tool_name.startswith("connectors__"):
        return f"the result of the connector tool {tool_name}"
    return f"the result of the tool {tool_name}"
