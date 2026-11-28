"""vLLM Semantic Router (System Duo) model provider plugin for Hermes Agent."""

from __future__ import annotations

from providers import register_provider
from providers.base import ProviderProfile


class VllmSrProfile(ProviderProfile):
    """System Two inference provider routed through vLLM Semantic Router."""


vllm_sr = VllmSrProfile(
    name="vllm-sr",
    aliases=("system-duo",),
    display_name="System Duo (vLLM Semantic Router)",
    description="vLLM Semantic Router — dynamic model routing via vllm-sr/auto",
    signup_url="https://app.vllm-sr.ai",
    env_vars=("VLLM_SR_API_KEY", "VLLM_SR_BASE_URL"),
    base_url="https://app.vllm-sr.ai/v1",
    auth_type="api_key",
    supports_vision=True,
    fallback_models=("vllm-sr/auto",),
    model_capabilities={
        "vllm-sr/auto": {
            "supports_vision": True,
            "supports_tools": True,
            "context_window": 1048576,
            "model_family": "vllm-sr",
        },
    },
)

register_provider(vllm_sr)
