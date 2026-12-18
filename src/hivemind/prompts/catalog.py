from __future__ import annotations

from .system_catalog import AGENT_PROMPTS


def list_profiles() -> list[str]:
    return sorted(AGENT_PROMPTS.keys())


def get_profile_prompt(name: str) -> str:
    key = name.strip().lower()
    if key not in AGENT_PROMPTS:
        available = ", ".join(list_profiles())
        raise KeyError(f"Unknown agent profile '{name}'. Available profiles: {available}")
    return AGENT_PROMPTS[key]
