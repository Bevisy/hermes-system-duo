"""Triage reflex (`pre_llm_call`): classifies incoming user requests and injects concise hints."""

from __future__ import annotations

from typing import Any

from ..client import DecisionClient, compact_answer, yes
from ..config import DuoConfig
from ..questions import EFFORT_LEVELS, TRIAGE
from ..trace import TraceLogger, clip
from .state import ConversationStateStore


def _fmt_ms(ms: float) -> str:
    return f"{round(ms)} ms" if round(ms) < 1000 else f"{ms / 1000.0:.1f} s"


def make_triage_hook(
    client: DecisionClient,
    config: DuoConfig,
    state_store: ConversationStateStore,
    trace: TraceLogger,
):
    """Build a `pre_llm_call` callback that records the user turn and optionally injects a Triage brief."""

    def on_pre_llm_call(user_message: str = "", turn_id: str = "", **kwargs: Any) -> dict[str, Any] | None:
        conv_key = state_store.key_from_kwargs(kwargs)
        text = (user_message or "").strip()
        if not text:
            return None

        st = state_store.on_user_turn(conv_key, text, turn_id=turn_id)
        trace.write({"ev": "user", "session": conv_key, "turn": turn_id, "text": clip(text, 2000)})

        if not config.triage or not client.has_key():
            return None

        try:
            response = client.ask(
                model=config.model,
                questions=TRIAGE,
                inputs=[{"state": clip(text, 12000)}],
                timeout_s=config.hook_timeout_s,
                retries=config.hook_retries,
            )
            answers = response["answers"][0]
            kind = answers.get("kind") or {}
            effort = answers.get("effort") or {}
            unclear = yes(answers.get("unclear"))
            risky = yes(answers.get("risky"))

            effort_score = effort.get("score")
            st.triage = {
                "kind": kind.get("choice"),
                "effort": effort_score,
                "unclear": unclear,
                "risky": risky,
            }
            effort_label = (
                EFFORT_LEVELS[min(3, max(0, round(effort_score)))]
                if isinstance(effort_score, (int, float))
                else "?"
            )

            hints: list[str] = []
            if kind.get("choice") == "data":
                hints.append("Same judgment over many items: use the system_one tool on the file.")
            if isinstance(effort_score, (int, float)) and effort_score >= 1.8:
                hints.append("Plan the steps first, then verify the result before you finish.")
            if unclear is not None and unclear >= 0.6:
                hints.append("Ask the user one short clarifying question before acting.")
            if risky is not None and risky >= 0.5:
                hints.append("Be careful: prefer reversible steps and confirm destructive ones.")

            conf = kind.get("confidence")
            conf_s = f"{conf:.2f}" if isinstance(conf, (int, float)) else "?"
            eff_s = f"{effort_score:.1f}" if isinstance(effort_score, (int, float)) else "?"
            unc_s = f"{unclear:.2f}" if unclear is not None else "?"
            rsk_s = f"{risky:.2f}" if risky is not None else "?"
            line = f"kind {kind.get('choice', '?')} ({conf_s}) · effort {effort_label} ({eff_s} of 3) · unclear {unc_s} · risky {rsk_s}"
            brief = f"[System One triage · {response['model']} · {_fmt_ms(response['ms'])}] Request assessment: {line}"
            if hints:
                brief += "\n" + " ".join(hints)

            trace.write(
                {
                    "ev": "s1",
                    "reflex": "triage",
                    "session": conv_key,
                    "turn": turn_id,
                    "model": response["model"],
                    "ms": round(response["ms"]),
                    "answers": {k: compact_answer(v) for k, v in answers.items()},
                    "hints": hints,
                }
            )
            return {"context": brief}
        except Exception as exc:
            trace.write({"ev": "s1", "reflex": "triage", "session": conv_key, "turn": turn_id, "error": str(exc)})
            return None

    return on_pre_llm_call
