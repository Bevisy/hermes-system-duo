"""JSON schemas for System Duo model-facing tools."""

from __future__ import annotations

from ..questions import SENSITIVE_LABELS

SYSTEM_ONE_SCHEMA = {
    "name": "system_one",
    "description": (
        "Ask System One, a fast decision model, typed questions about many items at once "
        "(records of a .jsonl, .json, or .csv file, lines of a .txt file, or inline items) "
        "and get calibrated probabilities back in seconds instead of reading every item yourself. "
        "Use it whenever the same judgment applies to many items: routing, labeling, filtering, "
        "triage, scoring, ranking, moderation, finding/redacting personal data (preset pii), "
        "or checking claims against sources (preset halu / evidence). "
        "Writes one result row per item to an output file (.jsonl or .csv) and returns a summary."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "questions": {
                "type": "object",
                "description": (
                    "Mapping of question_id -> question spec. Supported kinds: "
                    '{"type": "choice", "instructions": "...", "criteria": {"opt": "desc"}}, '
                    '{"type": "noul", "instructions": "..."}, '
                    '{"type": "score", "instructions": "...", "criteria": ["1 = low", "2 = mid", "3 = high"]}, '
                    '{"type": "span", "criteria": {"LABEL": "desc"}, "threshold": 0.5}, '
                    f'{{"preset": "pii" | "halu" | "evidence"}} (pii default labels: {", ".join(SENSITIVE_LABELS)}), '
                    '{"signal": "attack" | "p_harm" | "r_harm" | "r_refusal" | "domain" | "factcheck" | "feedback" | "modality" | "scenario"}.'
                ),
            },
            "file": {
                "type": "string",
                "description": "Path to a .jsonl, .json (array), .csv, or .txt (one item per line) file holding the items.",
            },
            "items": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Inline string items for short lists without a file.",
            },
            "images": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Image paths (PNG, JPEG, WebP); each image is one item (supports box/choice/noul/score questions).",
            },
            "annotate": {
                "description": "For images with box questions: true for <name>.annotated.png beside each image, or a folder/.png path.",
            },
            "text_field": {
                "type": "string",
                "description": "For .jsonl/.json/.csv: field name (or comma-separated names) holding each item's text. Default: all fields.",
            },
            "id_field": {
                "type": "string",
                "description": 'For .jsonl/.json/.csv: field holding each item id. Default: "id" when present, else row number.',
            },
            "context": {
                "type": "string",
                "description": "Short context prepended before every item (what the items are and whose).",
            },
            "sources": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Source files items should agree with (for preset halu / evidence).",
            },
            "state_fields": {
                "type": "object",
                "description": 'Map state parts to record fields, e.g. {"user": "question", "answer": "reply"}.',
            },
            "redact": {
                "description": "Write a redacted copy replacing marked PII/span text with [LABEL]: true for <file>.redacted.<ext>, or a target path.",
            },
            "output": {
                "type": "string",
                "description": "Output path (.jsonl or .csv). Default: <file>.s1.jsonl beside the input file, or ./system-one-results.jsonl.",
            },
            "model": {
                "type": "string",
                "description": "Override decision model for choice/noul/score questions.",
            },
            "span_model": {
                "type": "string",
                "description": "Override model for span/preset/signal questions.",
            },
        },
        "required": ["questions"],
    },
}

SYSTEM_ONE_SCREEN_SCHEMA = {
    "name": "system_one_screen",
    "description": (
        "Look at one screenshot with System One, a fast vision decision model, while operating a UI "
        "(browser or desktop app): locate targets (pixel bounding box + click center), check what the screen shows, "
        "verify an expected state, and compare before/after screenshots to judge whether the last action succeeded. "
        "Coordinates are pixels from the top-left corner."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "image": {"type": "string", "description": "Path to the current screenshot (PNG, JPEG, or WebP)."},
            "find": {
                "type": "object",
                "description": 'Targets to locate as {"id": "what it is"}, e.g. {"save": "the Save button"}.',
            },
            "check": {
                "type": "object",
                "description": "Typed noul/choice/score questions about the screenshot.",
            },
            "expect": {
                "type": "string",
                "description": "What the screen should show now in plain words (answered yes/no).",
            },
            "before": {
                "type": "string",
                "description": "Path to the screenshot from before the last action.",
            },
            "action": {
                "type": "string",
                "description": "Description of the action performed between `before` and `image`.",
            },
            "annotate": {
                "description": "Write a PNG copy with red boxes and blue click points (true, folder path, or .png path).",
            },
            "model": {
                "type": "string",
                "description": "Override vision decision model (default: vllm-sr/vela3-turbo).",
            },
        },
        "required": ["image"],
    },
}
