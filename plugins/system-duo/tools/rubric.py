"""Tolerant Rubric parser and normalizer for `system_one` (modeled after @vllm-sr/dsh rubric.js)."""

from __future__ import annotations

import json
from typing import Any

from ..questions import ROUTER_SIGNALS

_TYPE_ALIASES = {
    "yes_no": "noul",
    "yesno": "noul",
    "boolean": "noul",
    "bool": "noul",
    "classification": "choice",
    "classify": "choice",
    "category": "choice",
    "rating": "score",
    "scale": "score",
    "bbox": "box",
    "bounding_box": "box",
    "spans": "span",
    "extract": "span",
}

_PRESET_ALIASES = {"hallucination": "halu", "hallucinations": "halu", "grounded": "evidence"}
_SIGNAL_ALIASES = {"jailbreak": "attack", "injection": "attack", "harm": "p_harm"}
_INSTR_KEYS = ("instructions", "question", "description", "prompt", "query", "target", "what", "find")


def _parse_json_layers(raw: Any) -> Any:
    val = raw
    for _ in range(2):
        if isinstance(val, str):
            val = json.loads(val)
        else:
            break
    return val


def parse_rubric(raw_questions: Any) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Parse and normalize a System Two rubric into canonical question specs + notes."""
    notes: list[str] = []
    parsed = _parse_json_layers(raw_questions)
    if isinstance(parsed, list):
        rebuilt: dict[str, Any] = {}
        for idx, item in enumerate(parsed, start=1):
            if isinstance(item, dict):
                qid = str(item.get("id") or item.get("name") or f"q{idx}")
                rebuilt[qid] = {k: v for k, v in item.items() if k not in ("id", "name")}
        parsed = rebuilt
        notes.append("read list of questions by id")

    if not isinstance(parsed, dict) or not parsed:
        raise ValueError("questions must be a non-empty object mapping question_id -> spec")

    # Single question written directly instead of {id: spec}
    if any(k in parsed for k in ("type", "preset", "signal")) and all(not isinstance(v, dict) for k, v in parsed.items() if k not in ("criteria", "options", "labels")):
        parsed = {"answer": parsed}
        notes.append("wrapped single question under id 'answer'")

    normalized: dict[str, dict[str, Any]] = {}
    for qid_raw, spec in parsed.items():
        qid = str(qid_raw).strip()
        if not qid:
            continue
        if isinstance(spec, str):
            normalized[qid] = {"type": "noul", "instructions": spec, "_route": "base", "_api_key": qid}
            notes.append(f"read '{qid}' string as yes/no question")
            continue
        if not isinstance(spec, dict):
            raise ValueError(f"question '{qid}' must be an object")

        # Unwrap {"where": {"box": {...}}}
        if len(spec) == 1:
            only_k, only_v = next(iter(spec.items()))
            mapped_k = _TYPE_ALIASES.get(str(only_k).lower(), str(only_k).lower())
            if mapped_k in ("choice", "noul", "score", "box", "span") and isinstance(only_v, dict):
                spec = {"type": mapped_k, **only_v}
                notes.append(f"unwrapped '{qid}' from '{only_k}'")

        # Preset
        if "preset" in spec:
            preset = str(spec["preset"]).strip().lower()
            preset = _PRESET_ALIASES.get(preset, preset)
            if preset not in ("pii", "halu", "evidence"):
                raise ValueError(f"question '{qid}': unknown preset '{preset}' (use pii, halu, or evidence)")
            if preset == "evidence":
                normalized[qid] = {"type": "span", "criteria": ["evidence"], "over": "context", "preset": "evidence", "_route": "span", "_api_key": qid}
            else:
                normalized[qid] = {"preset": preset, "_route": "span", "_api_key": qid}
            continue

        # Signal
        if "signal" in spec:
            sig = str(spec["signal"]).strip()
            sig = _SIGNAL_ALIASES.get(sig.lower(), sig)
            if sig not in ROUTER_SIGNALS:
                raise ValueError(f"question '{qid}': unknown signal '{sig}'")
            sdef = ROUTER_SIGNALS[sig]
            normalized[qid] = {
                "type": "choice",
                "instructions": sdef["instructions"],
                "criteria": sdef["criteria"],
                "signal": sig,
                "_route": "span",
                "_api_key": sig,
            }
            continue

        raw_type = str(spec.get("type") or "").strip().lower()
        qtype = _TYPE_ALIASES.get(raw_type, raw_type)

        # Infer type when omitted
        if not qtype:
            crit = spec.get("criteria") or spec.get("options") or spec.get("levels") or spec.get("labels")
            if isinstance(crit, dict):
                keys_lower = {str(k).lower() for k in crit}
                if keys_lower in ({"yes", "no"}, {"true", "false"}):
                    qtype = "noul"
                else:
                    qtype = "choice"
            elif isinstance(crit, list):
                qtype = "score"
            else:
                qtype = "noul"
            notes.append(f"inferred type '{qtype}' for '{qid}'")

        if qtype not in ("choice", "noul", "score", "box", "span"):
            raise ValueError(f"question '{qid}': unsupported type '{qtype}' (use choice, noul, score, box, span, preset, or signal)")

        wire: dict[str, Any] = {"type": qtype}
        for ik in _INSTR_KEYS:
            if isinstance(spec.get(ik), str) and spec[ik].strip():
                wire["instructions"] = spec[ik].strip()
                break

        if qtype == "choice":
            crit = spec.get("criteria") if "criteria" in spec else spec.get("options")
            if isinstance(crit, list):
                wire["criteria"] = {str(o): str(o) for o in crit}
            elif isinstance(crit, dict):
                wire["criteria"] = crit
            else:
                raise ValueError(f"choice question '{qid}' requires 'criteria' with 2+ options")
        elif qtype == "score":
            crit = spec.get("criteria") if "criteria" in spec else spec.get("levels")
            if isinstance(crit, dict):
                wire["criteria"] = [f"{k}: {v}" for k, v in crit.items()]
            elif isinstance(crit, list):
                wire["criteria"] = [str(x) for x in crit]
            else:
                raise ValueError(f"score question '{qid}' requires 'criteria' list of ordered levels")
        elif qtype == "span":
            crit = spec.get("criteria") if "criteria" in spec else spec.get("labels")
            if isinstance(crit, str):
                # "ERROR: error code; COMPETITOR: another product"
                parts = [p.strip() for p in crit.split(";") if p.strip()]
                crit = {p.split(":", 1)[0].strip(): (p.split(":", 1)[1].strip() if ":" in p else p) for p in parts}
            elif isinstance(crit, list):
                crit = {str(lbl): str(lbl) for lbl in crit}
            if not isinstance(crit, dict) or not crit:
                raise ValueError(f"span question '{qid}' requires 'criteria' mapping label -> description")
            wire["criteria"] = crit
            if "over" in spec:
                wire["over"] = str(spec["over"])
            if "threshold" in spec:
                th = spec["threshold"]
                if isinstance(th, dict) and "min" in th:
                    th = th["min"]
                th_f = float(th)
                if th_f > 1.0 and th_f <= 100.0:
                    th_f /= 100.0
                wire["threshold"] = th_f
        elif qtype == "box":
            if "instructions" not in wire:
                raise ValueError(f"box question '{qid}' requires 'instructions' naming what to locate")

        route = "span" if qtype == "span" else "base"
        wire["_route"] = route
        wire["_api_key"] = qid
        normalized[qid] = wire

    return normalized, notes
