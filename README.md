# hermes-system-duo

System Duo plugin suite for [Hermes Agent](https://github.com/NousResearch/hermes-agent) — giving Hermes a fast **System One** (decision models `vllm-sr/d3-ultra` and `vllm-sr/vela3-turbo`) beside **System Two** (`vllm-sr/auto` via [vLLM Semantic Router](https://github.com/vllm-project/semantic-router), or any model you choose).

## What System One Does in Hermes

- **Triage** (`pre_llm_call`): classifies each request (`kind`, `effort`, `unclear`, `risky`) and injects concise hints before System Two plans.
- **Guard** (`pre_tool_call`): reviews risky tool calls (`terminal`, `write_file`, `patch`, `execute_code`, `web_extract`, `mcp__*`, `connectors__*`) in overlapping windows with `p_harm`/`r_harm` signals and danger-span highlighting (`allow` / `approve` / `block`).
- **Shield** (`transform_tool_result`): screens tool outputs (JSON envelopes and plain text) for prompt injection and strips injected spans/lines before System Two reads them.
- **Privacy** (`transform_tool_result`): masks sensitive personal data (`[LABEL]`) before System Two reads external tool results.
- **Done-check** (`pre_verify` + `post_llm_call`): checks completion, edit verification, `r_refusal`, and unsupported claims (`halu`), steering System Two back when work is unfinished or unverified.
- **`system_one` tool**: batch rubric evaluation over `.jsonl`, `.json`, `.csv`, `.txt`, inline items, and `images` (`choice`, `noul`, `score`, `box`, `span`, presets `pii`/`halu`/`evidence`, router signals), with optional redacted copies, stable HMAC-SHA256 pseudonyms, and PNG bounding-box annotations.
- **`system_one_screen` tool**: visual grounding (`find`), state checks (`check`/`expect`), before/after action verification, and PNG click-point annotation for computer use.
- **System Two routing (`vllm-sr` provider + `llm_request` middleware)**: adds `vllm-sr/auto` to `hermes model`, keeps user prompts last for semantic routing, and attaches `x-session-id` / `x-conversation-id` / `x-vsr-debug` headers for session stickiness.
- **Hermes Desktop panel**: unified ESM panel (`plugins/system-duo/desktop/plugin.js`) rendering live System One decisions via `plugin.system-duo.decision` events and `plugin.system-duo.trace.recent` RPC.

## Quick Start

```bash
cp -r plugins/system-duo ~/.hermes/plugins/system-duo
mkdir -p ~/.hermes/plugins/model-providers
cp -r plugins/model-providers/vllm-sr ~/.hermes/plugins/model-providers/vllm-sr

hermes plugins enable system-duo
hermes duo auth   # request a free research/evaluation key from app.vllm-sr.ai
```

Full documentation: [docs/reference.md](./docs/reference.md) · [CHANGELOG.md](./CHANGELOG.md).

## License

Apache-2.0. See [LICENSE](./LICENSE).
