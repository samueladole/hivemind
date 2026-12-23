from __future__ import annotations

from datetime import datetime, timezone
from time import perf_counter
from typing import Any

from hivemind.agents.base import BaseAgent
from hivemind.config import settings
from hivemind.memory import JSONLMemoryStore
from hivemind.observability import elapsed_ms, new_run_id, timed
from hivemind.prompts.catalog import get_profile_prompt
from hivemind.services import get_chat_model
from hivemind.tools import get_builtin_tools


def run_profile(
    request: str,
    *,
    profile: str,
    model=None,
    provider: str | None = None,
    model_name: str | None = None,
    temperature: float | None = None,
    use_memory: bool | None = None,
    session_id: str | None = None,
    return_state: bool = False,
) -> str | dict[str, Any]:
    """Run a single prompt-profile agent directly (no orchestrator graph)."""
    run_id = new_run_id()
    start = perf_counter()
    memory_enabled = settings.hivemind_memory_enabled if use_memory is None else use_memory
    memory_context = ""
    store = JSONLMemoryStore(settings.hivemind_memory_path)
    if memory_enabled:
        memory_context = store.recent_context(
            limit=max(0, settings.hivemind_memory_max_runs),
            session_id=session_id,
        )

    model = model or get_chat_model(provider=provider, model=model_name, temperature=temperature)
    agent = BaseAgent(
        name=profile,
        system_prompt=get_profile_prompt(profile),
        model=model,
        tools=get_builtin_tools(),
    )
    context = f"User request:\n{request}"
    if memory_context:
        context += f"\n\nRelevant prior interactions (local memory):\n{memory_context}"
    timings: dict[str, float] = {}
    with timed(timings, profile):
        response = agent.run(request, context=context)

    result: dict[str, Any] = {
        "request": request,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "duration_ms": elapsed_ms(start),
        "agent_timings_ms": timings,
        "session_id": session_id or "",
        "profile": profile,
        "provider": provider or settings.hivemind_provider,
        "model_name": model_name or settings.hivemind_model,
        "final_response": response,
    }
    if temperature is not None:
        result["temperature"] = temperature

    if memory_enabled and response:
        store.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "run_id": run_id,
                "duration_ms": result["duration_ms"],
                "agent_timings_ms": timings,
                "session_id": session_id,
                "mode": "profile",
                "profile": profile,
                "provider": result["provider"],
                "model": result["model_name"],
                "request": request,
                "final_response": response,
            }
        )

    if return_state:
        return result
    return response.strip()
