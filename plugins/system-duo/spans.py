"""Span placement, windowing, sentence/command expansion, and masking helpers."""

from __future__ import annotations

import re
from typing import Any, Callable


def windows(text: str, size: int) -> list[dict[str, Any]]:
    """Split text into non-overlapping chunks <= size, preferring line breaks or spaces."""
    if not text:
        return []
    out: list[dict[str, Any]] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + size)
        if end < n:
            nl = text.rfind("\n", start, end)
            if nl >= start + int(size * 0.7):
                end = nl + 1
            else:
                sp = text.rfind(" ", start, end)
                if sp >= start + int(size * 0.85):
                    end = sp + 1
        out.append({"start": start, "end": end, "text": text[start:end]})
        start = end
    return out


def place_spans(
    raw_spans: Any,
    text: str,
    *,
    min_p: float = 0.0,
    overlaps: bool = False,
) -> list[dict[str, Any]]:
    """Normalize Decision API span items onto valid offsets in text."""
    if not isinstance(raw_spans, list) or not text:
        return []
    n = len(text)
    placed: list[dict[str, Any]] = []
    for item in raw_spans:
        if not isinstance(item, dict):
            continue
        p = item.get("probability", item.get("p", item.get("score", 1.0)))
        if not isinstance(p, (int, float)) or float(p) < min_p:
            continue
        start = item.get("start")
        end = item.get("end")
        if not isinstance(start, int) or not isinstance(end, int):
            continue
        start = max(0, min(n, start))
        end = max(start, min(n, end))
        if end <= start:
            continue
        placed.append(
            {
                "start": start,
                "end": end,
                "label": str(item.get("label") or "SPAN"),
                "probability": float(p),
                "text": text[start:end],
            }
        )
    if overlaps:
        placed.sort(key=lambda s: (s["start"], -s["end"]))
        return placed
    # Non-overlapping: highest probability wins
    placed.sort(key=lambda s: (-s["probability"], s["start"], -(s["end"] - s["start"])))
    kept: list[dict[str, Any]] = []
    for cand in placed:
        if any(cand["start"] < k["end"] and cand["end"] > k["start"] for k in kept):
            continue
        kept.append(cand)
    kept.sort(key=lambda s: s["start"])
    return kept


def trim_span(span: dict[str, Any], text: str) -> dict[str, Any] | None:
    s, e = span["start"], span["end"]
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    if e <= s:
        return None
    return {**span, "start": s, "end": e, "text": text[s:e]}


def to_sentences(text: str, spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expand spans to sentence/line boundaries and merge adjacent ones."""
    if not spans:
        return []
    n = len(text)
    expanded: list[dict[str, Any]] = []
    for sp in spans:
        s, e = sp["start"], sp["end"]
        while s > 0 and text[s - 1] not in "\n.!?;":
            s -= 1
        while s < e and text[s].isspace():
            s += 1
        while e < n and text[e] not in "\n.!?":
            e += 1
        if e < n and text[e] in ".!?":
            e += 1
        expanded.append({**sp, "start": s, "end": e, "text": text[s:e]})
    return joined(expanded)


def to_commands(text: str, spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expand danger spans to shell command segments (separated by newline/&&/||/;/|)."""
    if not spans:
        return []
    n = len(text)
    expanded: list[dict[str, Any]] = []
    for sp in spans:
        s, e = sp["start"], sp["end"]
        while s > 0 and text[s - 1] not in "\n;&|":
            s -= 1
        while s < e and text[s].isspace():
            s += 1
        while e < n and text[e] not in "\n;&|":
            e += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            expanded.append({**sp, "start": s, "end": e, "text": text[s:e]})
    return joined(expanded)


def joined(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not spans:
        return []
    ordered = sorted(spans, key=lambda s: (s["start"], s["end"]))
    merged: list[dict[str, Any]] = [dict(ordered[0])]
    for sp in ordered[1:]:
        last = merged[-1]
        if sp["start"] <= last["end"]:
            if sp["end"] > last["end"]:
                last["end"] = sp["end"]
                last["text"] = last.get("text", "")
            last["probability"] = max(last.get("probability", 0.0), sp.get("probability", 0.0))
        else:
            merged.append(dict(sp))
    return merged


def everywhere(text: str, spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Propagate masked PII values to every literal recurrence in text."""
    out = list(spans)
    seen_values: dict[str, str] = {}
    for sp in spans:
        val = sp["text"].strip()
        if len(val) >= 4 and val not in seen_values:
            seen_values[val] = sp["label"]
    for val, label in seen_values.items():
        pos = 0
        while True:
            idx = text.find(val, pos)
            if idx < 0:
                break
            out.append({"start": idx, "end": idx + len(val), "label": label, "probability": 1.0, "text": val})
            pos = idx + len(val)
    return out


def replace_spans(text: str, spans: list[dict[str, Any]], replacer: Callable[[dict[str, Any]], str]) -> str:
    if not spans:
        return text
    ordered = sorted(spans, key=lambda s: s["start"])
    parts: list[str] = []
    cursor = 0
    for sp in ordered:
        s, e = sp["start"], sp["end"]
        if s < cursor:
            continue
        parts.append(text[cursor:s])
        parts.append(replacer(sp))
        cursor = e
    parts.append(text[cursor:])
    return "".join(parts)


def mask_label(span: dict[str, Any]) -> str:
    return f"[{span['label']}]"


def label_counts(spans: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for sp in spans:
        lbl = sp["label"]
        counts[lbl] = counts.get(lbl, 0) + 1
    return counts


_ID_CODE_RE = re.compile(r"^[A-Z]{1,4}-\d{2,}$")


def not_personal(span: dict[str, Any], text: str) -> bool:
    """Filter out obvious false positives like ticket/issue IDs (C-2087) marked as PERSON."""
    val = span["text"].strip()
    if span["label"] == "PERSON" and _ID_CODE_RE.match(val):
        return True
    return False
