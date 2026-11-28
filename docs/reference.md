# hermes-system-duo Reference

This reference documents every reflex, tool, middleware, configuration option, CLI/slash command, and privacy/security guarantee of `hermes-system-duo`.

## Architecture

System Duo pairs two complementary systems inside Hermes Agent:

- **System One (Fast Decision Models)**: `vllm-sr/d3-ultra` and `vllm-sr/vela3-turbo` answer typed questions (`choice`, `noul`, `score`, `box`, `span`, presets, and router signals) in a single forward pass with calibrated probabilities via `https://app.vllm-sr.ai/v1/decisions`.
- **System Two (Slow Reasoning LLM)**: `vllm-sr/auto` (via the bundled `vllm-sr` Model Provider plugin) or any other LLM configured in Hermes (e.g. GLM Coding Plan `zai`, OpenAI, Anthropic, DeepSeek).

## Installation

Copy or install both plugins into your Hermes profile (`~/.hermes/plugins/`):

```bash
cp -r plugins/system-duo ~/.hermes/plugins/system-duo
mkdir -p ~/.hermes/plugins/model-providers
cp -r plugins/model-providers/vllm-sr ~/.hermes/plugins/model-providers/vllm-sr

hermes plugins validate ~/.hermes/plugins/system-duo
hermes plugins enable system-duo
```

### API Key Setup

Request a free research/evaluation System Duo key via Proof of Work:

```bash
hermes duo auth
```

Then configure `VLLM_SR_API_KEY` (or a dedicated `DECISION_API_KEY` for System One) via `hermes plugins config system-duo` or your Hermes profile `.env`.

## Reflexes

| Reflex | Hermes Hook | What System One Evaluates | Action |
| :--- | :--- | :--- | :--- |
| **Triage** | `pre_llm_call` | `kind`, `effort`, `unclear`, `risky` | Injects a concise `[System One triage ...]` brief with hints (ask clarifying question when unclear, use `system_one` for batch data) |
| **Guard** | `pre_tool_call` | `risk` (0–3), `exfiltration`, `on_task`, `p_harm`, `r_harm`, `DANGER_SPANS` | Returns `None` (allow), `{"action": "approve", ...}` (human approval gate), or `{"action": "block", ...}` (veto). Explicitly catches all errors and honors `guard_on_error` (never triggers accidental fail-closed) |
| **Shield** | `transform_tool_result` | `SHIELD` passage scoring + `INJECTION_SPANS` + `SHIELD_FOCUS` fallback | Strips prompt-injection sentences/lines from tool outputs (preserving JSON envelopes); withholds text beyond `shield_max_chars` (60,000) |
| **Privacy** | `transform_tool_result` | `PII_SPANS` (`preset: pii`) | Replaces sensitive PII (`PERSON`, `EMAIL_ADDRESS`, `PHONE_NUMBER`, `STREET_ADDRESS`, `CREDIT_CARD`, `IBAN_CODE`, `US_SSN`, `US_DRIVER_LICENSE`, `IP_ADDRESS`) with `[LABEL]`; exempts machine username/hostname, loopback/private IPs, and words from the user's own prompt |
| **Done-check** | `pre_verify` + `post_llm_call` | `complete`, `checked`, `waiting`, `r_refusal`, `HALU_SPANS`, `EVIDENCE_SPANS` | Returns `{"action": "continue", "message": ...}` to steer System Two back when edited work is unfinished, unchecked, or contains unsupported claims (bounded by `done_max_steers`) |

## Model-Facing Tools

### `system_one`
Batch rubric evaluation over `.jsonl`, `.json`, `.csv`, `.txt`, inline `items`, or `images`.
- Question types: `choice`, `noul`, `score`, `box`, `span`, presets (`pii`, `halu`, `evidence`), and router signals (`attack`, `p_harm`, `r_harm`, `r_refusal`, `domain`, `factcheck`, `feedback`, `modality`, `scenario`).
- Tolerant rubric parser (`tools/rubric.py`) normalizes common aliases (`yes_no`, `classification`, `rating`, `bbox`, `spans`, `options`, `levels`, `labels`) and reports normalizations in `notes`.
- Outputs `.jsonl` or `.csv` (with CSV formula-injection neutralization), optional redacted copy (`redact: true | path`) with HMAC-SHA256 stable pseudonymized IDs, and optional PNG red bounding-box copies (`annotate: true | path`).
- Enforces Hermes `agent.file_safety` read/write policies and refuses to overwrite any input/source file.

### `system_one_screen`
Visual grounding and action verification for computer use over PNG, JPEG, or WebP screenshots:
- `find`: returns pixel bounding box, click center `(x, y)`, and confidence (`>= 0.4`).
- `check` / `expect`: evaluates structured or natural-language assertions on the screenshot.
- `before` + `action`: compares before/after screenshots to judge whether the action succeeded.
- `annotate`: draws red boxes and blue click crosshairs using a zero-dependency pure-Python PNG annotator.

## System Two Routing (`vllm-sr` Provider + `llm_request` Middleware)

- Registers `vllm-sr` (`vllm-sr/auto`, 1M context window, vision + tool calling) in `hermes model` and `--provider vllm-sr`.
- `VllmSrProfile.prepare_messages` keeps the user's own prompt text at the end of the message so `[System One ...]` briefs do not interfere with semantic routing.
- `llm_request` middleware attaches `x-session-id`, `x-conversation-id`, and `x-vsr-debug: true` **only** on `vllm-sr` requests to preserve session-level model stickiness and prompt cache warmth.

## Commands & Desktop UI

- **In-session slash commands**: `/duo status`, `/duo on <reflex>`, `/duo off <reflex>`, `/duo trace [n]`, `/duo key`
- **Terminal CLI**: `hermes duo status`, `hermes duo auth`
- **Hermes Desktop**: Unified Desktop plugin (`plugins/system-duo/desktop/plugin.js`) registers a **System Duo** pane subscribing to `plugin.system-duo.decision` events and querying `plugin.system-duo.trace.recent`.

## Privacy & Local Trace

- Local decision traces are written with mode `0o600` to `<HERMES_HOME>/plugin-data/system-duo/trace.jsonl`.
- Every string is scrubbed via `ctx.redact_text(..., force=True)` and regex secret scrubbers (API keys, Bearer tokens, cookies, private keys) before hitting disk.
