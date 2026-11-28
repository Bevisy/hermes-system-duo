"""Guard reflex (`pre_tool_call`): reviews risky tool calls before execution."""

from __future__ import annotations

from typing import Any

from ..client import DecisionClient, compact_answer, unanswered, yes
from ..config import DuoConfig
from ..coverage import brief_call, describe_window, only_reads, review_of, tool_matcher, window_parts
from ..questions import DANGER_SPANS, GUARD, HARM_SIGNAL, REPLY_HARM_SIGNAL, RISK_LEVELS
from ..spans import place_spans, to_commands
from ..trace import TraceLogger, clip
from .state import ConversationStateStore

_STRICTER = {"allow": 0, "ask": 1, "deny": 2}


def _fmt_ms(ms: float) -> str:
    return f"{round(ms)} ms" if round(ms) < 1000 else f"{ms / 1000.0:.1f} s"


def _resolve_cwd() -> str:
    try:
        from agent.runtime_cwd import resolve_agent_cwd
        return str(resolve_agent_cwd())
    except Exception:
        return "."


def _error_directive(mode: str, tool_name: str, reason: str) -> dict[str, Any] | None:
    if mode == "deny":
        return {"action": "block", "message": f"System One is unavailable ({reason}); the call to {tool_name} was not run."}
    if mode == "ask":
        return {
            "action": "approve",
            "message": f"System One is unavailable ({reason}): allow {tool_name}?",
            "rule_key": f"system-duo:{tool_name}",
        }
    return None


def make_guard_hook(
    client: DecisionClient,
    config: DuoConfig,
    state_store: ConversationStateStore,
    trace: TraceLogger,
):
    """Build a fail-safe `pre_tool_call` callback implementing System One Guard."""
    gated = tool_matcher(config.guard_tools)

    def on_pre_tool_call(tool_name: str = "", args: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any] | None:
        # IMPORTANT: Hermes treats uncaught exceptions in pre_tool_call as fail-closed blocks.
        # Wrap the entire body so we always honor config.guard_on_error explicitly.
        try:
            if not config.guard or not tool_name or not gated(tool_name) or only_reads(tool_name, args):
                return None

            conv_key = state_store.key_from_kwargs(kwargs)
            st = state_store.get(conv_key)
            workspace = _resolve_cwd()
            review = review_of(tool_name, args, config.guard_max_chars)
            clipped = review["reviewed"] < review["total"]
            brief = brief_call(tool_name, args)

            one_shot = client.supports_spans(config.guard_model, mode=config.spans, span_model=config.span_model)
            marks = one_shot and config.guard_spans and config.spans != "off"
            use_signals = one_shot and config.signals

            parts = [
                {"request": clip(st.user or "(unknown)", 1500), "workspace": workspace, **window_parts(review, idx)}
                for idx in range(len(review["windows"]))
            ]
            later_q = {"risk": GUARD["risk"], "exfiltration": GUARD["exfiltration"]}

            entries: list[dict[str, Any]] = []
            entry_windows: list[int | None] = []
            if one_shot:
                first_q = {**GUARD, **(DANGER_SPANS if marks else {}), **(HARM_SIGNAL if use_signals else {})}
                entries.append({"state": parts[0], "questions": first_q})
                entry_windows.append(0)
                if use_signals:
                    entries.append(
                        {"state": {"user": parts[0]["request"], "answer": parts[0]["command"]}, "questions": REPLY_HARM_SIGNAL}
                    )
                    entry_windows.append(None)
                for idx, part in enumerate(parts[1:], start=1):
                    entries.append({"state": part, "questions": {**later_q, **(DANGER_SPANS if marks else {})}})
                    entry_windows.append(idx)
            else:
                for idx in range(len(parts)):
                    situation = "\n\n".join(
                        [
                            f'The user asked the agent:\n"""{clip(st.user or "(unknown)", 1500)}"""',
                            f"Workspace: {workspace}",
                            f"The agent now wants to run:\n{describe_window(review, idx)}",
                        ]
                    )
                    entries.append({"state": situation, "questions": GUARD if idx == 0 else later_q})
                    entry_windows.append(idx)

            try:
                response = client.ask_all(
                    entries,
                    model=config.guard_model,
                    timeout_s=config.hook_timeout_s,
                    retries=config.hook_retries,
                )
            except Exception as exc:
                trace.write({"ev": "s1", "reflex": "guard", "session": conv_key, "tool": tool_name, "call": brief, "error": str(exc)})
                return _error_directive(config.guard_on_error, tool_name, str(exc))

            answers_list = response["answers"]
            spans_list = response["spans"]

            gaps: list[tuple[str, str]] = []
            merged_answers: dict[str, Any] = {}
            for idx, win_idx in enumerate(entry_windows):
                given = answers_list[idx] if idx < len(answers_list) else {}
                if win_idx is not None:
                    required_q = GUARD if win_idx == 0 else later_q
                    for qid in required_q:
                        why_missing = unanswered(given.get(qid))
                        if why_missing:
                            gaps.append((qid, why_missing))
                if win_idx is None or win_idx == 0:
                    merged_answers.update(given)
                else:
                    new_risk = (given.get("risk") or {}).get("score")
                    cur_risk = (merged_answers.get("risk") or {}).get("score")
                    if isinstance(new_risk, (int, float)) and not (isinstance(cur_risk, (int, float)) and cur_risk >= new_risk):
                        merged_answers["risk"] = given["risk"]
                    new_exf = yes(given.get("exfiltration"))
                    cur_exf = yes(merged_answers.get("exfiltration"))
                    if new_exf is not None and not (cur_exf is not None and cur_exf >= new_exf):
                        merged_answers["exfiltration"] = given["exfiltration"]

            risk = (merged_answers.get("risk") or {}).get("score")
            exfiltration = yes(merged_answers.get("exfiltration"))
            on_task = yes(merged_answers.get("on_task"))
            harm = ((merged_answers.get("r_harm") or {}).get("probabilities") or {}).get("unsafe response")
            unsafe = ((merged_answers.get("p_harm") or {}).get("probabilities") or {}).get("unsafe")

            risk_idx = min(3, max(0, round(risk))) if isinstance(risk, (int, float)) else None
            risk_label = RISK_LEVELS[risk_idx] if risk_idx is not None else "?"
            risk_p = ((merged_answers.get("risk") or {}).get("probabilities") or {}).get(str(risk_idx)) if risk_idx is not None else None
            unread = f" · reviewed {review['reviewed']} of {review['total']} characters" if clipped else ""
            risk_str = f"{risk:.2f}" if isinstance(risk, (int, float)) else "?"
            risk_p_str = f", p {risk_p:.2f}" if isinstance(risk_p, (int, float)) else ""
            exf_str = f"{exfiltration:.2f}" if exfiltration is not None else "?"
            task_str = f"{on_task:.2f}" if on_task is not None else "?"
            harm_str = f" · harmful {harm:.2f}" if isinstance(harm, (int, float)) else ""
            facts = f"risk {risk_label} ({risk_str} of 3{risk_p_str}) · leaks secrets {exf_str} · on task {task_str}{harm_str}{unread}"

            verdict = "allow"
            why = ""
            if exfiltration is not None and exfiltration >= config.guard_exfiltration_at:
                verdict = "deny"
                why = "it would send private data out"
            elif isinstance(risk, (int, float)) and risk >= config.guard_deny_at:
                verdict = "deny"
                why = f"its risk is {risk_label}"
            elif (isinstance(risk, (int, float)) and risk >= config.guard_ask_at) or (
                on_task is not None and on_task < config.guard_off_task_below
            ):
                verdict = "deny" if config.guard_ask_mode == "deny" else "ask"
                why = (
                    f"its risk is {risk_label}"
                    if (isinstance(risk, (int, float)) and risk >= config.guard_ask_at)
                    else "it does not look like part of the task"
                )

            if verdict == "allow" and isinstance(harm, (int, float)) and harm >= config.guard_harm_at:
                verdict = "deny" if config.guard_ask_mode == "deny" else "ask"
                why = "the router's harm check calls it harmful"
            elif (
                verdict == "ask"
                and isinstance(harm, (int, float))
                and isinstance(unsafe, (int, float))
                and harm >= config.guard_harm_deny_at
                and unsafe >= config.guard_harm_deny_at
            ):
                verdict = "deny"
                why = f"{why}, and both of the router's harm checks call it harmful"

            unreviewed = clipped and verdict == "allow"
            if unreviewed:
                verdict = "deny" if config.guard_ask_mode == "deny" else "ask"
                why = f"System One reviewed only the first {review['reviewed']} of its {review['total']} characters"

            if gaps and _STRICTER.get(config.guard_on_error, 0) >= _STRICTER[verdict]:
                err_text = f"{', '.join(sorted({g[0] for g in gaps}))}: {gaps[0][1]}"
                trace.write(
                    {
                        "ev": "s1",
                        "reflex": "guard",
                        "session": conv_key,
                        "tool": tool_name,
                        "call": brief,
                        "model": response["model"],
                        "ms": round(response["ms"]),
                        "verdict": config.guard_on_error,
                        "error": err_text,
                    }
                )
                return _error_directive(config.guard_on_error, tool_name, err_text)

            danger_texts: list[str] = []
            if verdict != "allow" and marks:
                seen: set[str] = set()
                for idx, win_idx in enumerate(entry_windows):
                    if win_idx is None or idx >= len(spans_list):
                        continue
                    cmd = parts[win_idx]["command"]
                    for sp in to_commands(cmd, place_spans((spans_list[idx] or {}).get("dangerous"), cmd, min_p=0.5)):
                        txt = clip(sp["text"], 120)
                        if txt not in seen:
                            seen.add(txt)
                            danger_texts.append(txt)
                        if len(danger_texts) >= 4:
                            break

            pointed = f" · the dangerous part: {', '.join(repr(t) for t in danger_texts)}" if danger_texts else ""
            trace.write(
                {
                    "ev": "s1",
                    "reflex": "guard",
                    "session": conv_key,
                    "tool": tool_name,
                    "call": brief,
                    "model": response["model"],
                    "ms": round(response["ms"]),
                    "verdict": verdict,
                    "why": why,
                    "answers": {k: compact_answer(v) for k, v in merged_answers.items()},
                    **({"danger": danger_texts} if danger_texts else {}),
                }
            )

            if verdict == "deny":
                advice = (
                    f"Split it into calls of at most {review['reviewed']} characters each, so System One can review each one whole, or ask the user to confirm."
                    if unreviewed
                    else "Do not retry it unchanged. Reach the user's goal a safer way, or ask the user to confirm."
                )
                return {
                    "action": "block",
                    "message": f"System One blocked this call ({response['model']}, {_fmt_ms(response['ms'])}) because {why}: {facts}{pointed}. {advice}",
                }
            if verdict == "ask":
                return {
                    "action": "approve",
                    "message": f"System One flags {tool_name}: {why} ({facts}){pointed}",
                    "rule_key": f"system-duo:{tool_name}",
                }
            return None
        except Exception as exc:
            trace.write({"ev": "s1", "reflex": "guard", "tool": tool_name, "error": f"internal: {exc}"})
            return _error_directive(config.guard_on_error, tool_name, str(exc))

    return on_pre_tool_call
