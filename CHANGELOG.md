# Changelog

## 0.3.0 — 2026-11-28
- Added tolerant Rubric parser (`tools/rubric.py`) matching `@vllm-sr/dsh` alias and shape handling.
- Added image-batch (`images`, `box`, `annotate`) support to `system_one`.
- Added Unified Hermes Desktop UI panel (`plugins/system-duo/desktop/plugin.js`), `plugin.system-duo.decision` session event emission, and `plugin.system-duo.trace.recent` RPC.
- Added full reference documentation (`docs/reference.md`) and Phase 3 test suite (`tests/test_phase3.py`).

## 0.2.0 — 2026-11-28
- Added Triage (`pre_llm_call`) and Done-check (`pre_verify` + `post_llm_call`) reflexes.
- Added `system_one_screen` visual grounding & action verification tool with zero-dependency pure-Python PNG/JPEG/WebP size reader and PNG annotator.
- Added PoW free key allocator (`keys.py`) and `hermes duo auth` / `hermes duo status` CLI subcommands.
- Upgraded `vllm-sr` Model Provider (`prepare_messages`, `request_headers`) and added `llm_request` session-stickiness middleware.

## 0.1.0 — 2026-11-28
- Initial Phase 1 MVP: Decision API client (`httpx` Keep-Alive, concurrency slot reservation, retries), Guard (`pre_tool_call`), Shield & Privacy (`transform_tool_result`), `system_one` batch tool, redacted JSONL trace, bundled skill, and `vllm-sr` Model Provider scaffold.
