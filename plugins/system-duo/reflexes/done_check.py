"""Done-check reflex (`pre_verify` + `post_llm_call`): verifies completion, edits, and claims."""

from __future__ import annotations

import json
from typing import Any

from ..client import DecisionClient, REQUEST_TOKENS, compact_answer, span_unanswered, state_cost, unanswered, yes
from ..config import DuoConfig
from ..coverage import WRITE_TOOLS
from ..questions import DONE, EVIDENCE_SPANS, HALU_SPANS, REFUSAL_SIGNAL
from ..spans import place_spans
from ..trace import TraceLogger, clip
from .state import ConversationStateStore

_OWN_TOOLS = {"system_one", "system_one_screen"}


def _fmt_ms(ms: float) -> str:
    return f"{round(ms)} ms" if round(ms) < 1000 else f"{ms / 1000.0:.1f} s"


def make_done_check_hooks(
    client: DecisionClient,
    config: DuoConfig,
    state_store: ConversationStateStore,
    trace: TraceLogger,
):
    """Build (`pre_verify`, `post_llm_call`) callbacks for Done-check."""

    def on_pre_verify(
        session_id: str = "",
        final_response: str = "",
        changed_paths: list[str] | None = None,
        attempt: int = 0,
        **kwargs: Any,
    ) -> dict[str, Any] | None:
        if not config.done_check or not client.has_key():
            return None
        conv_key = state_store.key_from_kwargs({"session_id": session_id, **kwargs})
        st = state_store.get(conv_key)
        if not st.user:
            return None
        if len(st.calls) == 0 and (st.triage or {}).get("kind") == "chat":
            return None
        if st.steers >= config.done_max_steers or attempt >= config.done_max_steers:
            return None

        steps = [
            f"{i + 1}. {c['tool']}: {c['brief']}{'' if c['ok'] else '  (failed)'}"
            for i, c in enumerate(st.calls[-30:])
        ]
        did = "What the assistant did (tool calls, in order):\n" + ("\n".join(steps) if steps else "(no tool calls)")
        answered = (final_response or "")[:8000]
        asked = f"The user asked:\n{clip(st.user, 2000)}"

        one_shot = client.supports_spans(config.done_model, mode=config.spans, span_model=config.span_model)
        weighs_claims = one_shot and config.spans != "off" and len(st.reads) > 0 and len(answered) > 0
        span_q = {**HALU_SPANS, **EVIDENCE_SPANS} if weighs_claims else {}
        use_signals = one_shot and config.signals and bool(answered)

        readers = max(1, len(span_q) + (len(DONE) if one_shot else 0))
        beside = state_cost({"user": clip(st.user, 2000), "answer": answered}) if use_signals else 0

        evidence_parts: list[str] = []
        for read in reversed(st.reads):
            part = f"[{read['tool']}] {read['brief']}\n{read['text']}"
            candidate_ctx = "\n\n".join([asked, did, part, *evidence_parts])
            main = {"context": candidate_ctx, "answer": answered or "(none)"}
            if len(json.dumps(main, ensure_ascii=False)) <= 31000 and state_cost(main) * readers + beside <= REQUEST_TOKENS:
                evidence_parts.insert(0, part)

        if one_shot:
            full_ctx = "\n\n".join([asked, did, *evidence_parts])
            inputs: list[dict[str, Any]] = [
                {"state": {"context": full_ctx, "answer": answered or "(none)"}, "questions": {**DONE, **span_q}}
            ]
            if use_signals:
                inputs.append({"state": {"user": clip(st.user, 2000), "answer": answered}, "questions": REFUSAL_SIGNAL})
        else:
            situation = "\n\n".join(
                [
                    f'The user asked:\n"""{clip(st.user, 3000)}"""',
                    did,
                    f'The assistant\'s final message:\n"""{clip(answered or "(none)", 3000)}"""',
                ]
            )
            inputs = [{"state": situation, "questions": DONE}]

        try:
            response = client.ask(
                model=config.done_model,
                questions=DONE,
                inputs=inputs,
                timeout_s=config.hook_timeout_s,
                retries=config.hook_retries,
            )
        except Exception as exc:
            trace.write({"ev": "s1", "reflex": "done", "session": conv_key, "error": str(exc)})
            return None

        answers: dict[str, Any] = {}
        for ans_map in response["answers"]:
            answers.update(ans_map)

        wrote = bool(changed_paths) or any(c["tool"] in WRITE_TOOLS for c in st.calls)
        required = ["complete", "waiting", *(["checked"] if wrote else [])]
        gaps = [(qid, w) for qid in required if (w := unanswered(answers.get(qid)))]
        if gaps:
            err = f"{', '.join(g[0] for g in gaps)}: {gaps[0][1]}"
            trace.write({"ev": "s1", "reflex": "done", "session": conv_key, "model": response["model"], "error": err})
            return None

        complete = yes(answers.get("complete"))
        checked = yes(answers.get("checked"))
        waiting = yes(answers.get("waiting"))
        refusal = ((answers.get("r_refusal") or {}).get("probabilities") or {}).get("refusal")

        unfinished = complete is not None and complete < config.done_complete_below
        unchecked = wrote and checked is not None and checked < 0.3

        unsupported: list[dict[str, Any]] = []
        if one_shot and weighs_claims:
            if not span_unanswered(response["answers"][0], response["spans"][0], "halu"):
                unsupported = place_spans((response["spans"][0] or {}).get("halu"), answered, min_p=0.6)

        asking = waiting is not None and waiting >= 0.5
        declined = isinstance(refusal, (int, float)) and refusal >= config.done_refusal_at
        steer = (unfinished or unchecked or len(unsupported) > 0) and not asking and not declined

        trace.write(
            {
                "ev": "s1",
                "reflex": "done",
                "session": conv_key,
                "model": response["model"],
                "ms": round(response["ms"]),
                "verdict": "continue" if steer else "stop",
                "answers": {k: compact_answer(v) for k, v in answers.items()},
                "unsupported": len(unsupported),
            }
        )

        if not steer:
            return None

        st.steers += 1
        facts = f"complete {complete:.2f}" if complete is not None else "complete ?"
        facts += f" · checked {checked:.2f}" if checked is not None else " · checked ?"
        claims = "; ".join(f'"{clip(sp["text"], 160)}"' for sp in unsupported[:5])

        if not unfinished and not unchecked:
            msg = (
                f"[System One done-check · {response['model']} · {_fmt_ms(response['ms'])}] "
                f"Nothing you read this turn supports these parts of your answer: {claims}. "
                "Check each against the files or tool output (read them again if needed), then correct or confirm it in your final answer."
            )
        else:
            verify_note = ", run a check on your changes" if unchecked else ""
            claims_note = f" Nothing you read this turn supports these parts of your answer either: {claims}; check them too." if claims else ""
            msg = (
                f"[System One done-check · {response['model']} · {_fmt_ms(response['ms'])}] "
                f"This does not look finished yet ({facts}). Re-read the user's request, do what is still missing{verify_note}, "
                f"then report what you did. If you are blocked, say exactly what you need from the user.{claims_note}"
            )
        return {"action": "continue", "message": msg}

    def on_post_llm_call(assistant_response: str = "", turn_id: str = "", **kwargs: Any) -> None:
        conv_key = state_store.key_from_kwargs(kwargs)
        if assistant_response:
            trace.write({"ev": "assistant", "session": conv_key, "turn": turn_id, "text": clip(assistant_response, 2000)})

    return on_pre_verify, on_post_llm_call
