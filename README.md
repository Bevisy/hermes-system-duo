# hermes-system-duo

System Duo plugin suite for [Hermes Agent](https://github.com/NousResearch/hermes-agent) — bringing fast System One decision models (`vllm-sr/d3-ultra`, `vllm-sr/vela3-turbo`) and System Two dynamic routing (`vllm-sr/auto` via [vLLM Semantic Router](https://github.com/vllm-project/semantic-router)) into the Hermes agent loop.

## Architecture

- **`plugins/system-duo/`** — General Hermes plugin (Manifest v2):
  - **Guard** (`pre_tool_call`): reviews risky tool calls, secret exfiltration, and off-task actions before execution (`allow` / `approve` / `block`).
  - **Shield & Privacy** (`transform_tool_result`): strips prompt injections and masks sensitive PII (`[LABEL]`) from tool outputs before System Two reads them.
  - **Triage** (`pre_llm_call`): classifies incoming requests and injects concise routing/clarification hints.
  - **Done-check** (`pre_verify` + `post_llm_call`): verifies completion, checks edits, and flags unsupported claims.
  - **Tools**: `system_one` (batch rubric evaluation over records/images) and `system_one_screen` (GUI visual grounding & action verification).
  - **Bundled Skill**: `skills/system-duo/SKILL.md`.
- **`plugins/model-providers/vllm-sr/`** — Model Provider plugin registering `vllm-sr/auto` as System Two with session stickiness (`x-session-id` / `x-conversation-id`).

## Development Status

Project initialized (Phase 1 MVP scaffold). See `plugins/system-duo/plugin.yaml` and `plugins/model-providers/vllm-sr/plugin.yaml`.

## License

Apache-2.0. See [LICENSE](./LICENSE).
