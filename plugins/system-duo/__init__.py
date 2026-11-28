"""System Duo general plugin entry point for Hermes Agent."""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def register(ctx) -> None:
    """Register System Duo hooks, tools, prompt section, skills, and commands."""
    skills_dir = Path(__file__).parent / "skills"
    if skills_dir.is_dir():
        for child in sorted(skills_dir.iterdir()):
            skill_md = child / "SKILL.md"
            if child.is_dir() and skill_md.is_file():
                ctx.register_skill(child.name, skill_md)

    def _handle_duo(raw_args: str, **kwargs) -> str:
        sub = (raw_args or "").strip().lower()
        if sub in ("", "status"):
            return (
                "System Duo plugin loaded (scaffold v0.1.0).\n"
                f"  base_url: {ctx.get_config('base_url', default='https://app.vllm-sr.ai')}\n"
                f"  guard={ctx.get_config('guard', default=True)}, "
                f"shield={ctx.get_config('shield', default=True)}, "
                f"privacy={ctx.get_config('privacy', default=True)}, "
                f"triage={ctx.get_config('triage', default=True)}, "
                f"done_check={ctx.get_config('done_check', default=True)}"
            )
        return "Usage: /duo [status]"

    ctx.register_command(
        "duo",
        handler=_handle_duo,
        description="Inspect and control System Duo reflexes",
        args_hint="[status]",
    )
    logger.debug("system-duo plugin scaffold registered")
