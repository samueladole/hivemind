from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from time import perf_counter
from typing import Any

from langgraph.graph import END, START, StateGraph

from hivemind.agents import (
    AnalysisAgent,
    CodingAgent,
    OrchestratorAgent,
    ResearchAgent,
    ReviewerAgent,
)
from hivemind.config import settings
from hivemind.memory import JSONLMemoryStore
from hivemind.observability import elapsed_ms, new_run_id, timed
from hivemind.schema import HiveMindState
from hivemind.services import get_chat_model
from hivemind.tools import get_builtin_tools


def _build_context(state: HiveMindState) -> str:
    parts = [f"User request:\n{state['request']}"]
    memory_context = (state.get("memory_context") or "").strip()
    if memory_context:
        parts.append(f"Relevant prior interactions (local memory):\n{memory_context}")
    return "\n\n".join(parts)


def build_hivemind_graph(
    model=None,
    *,
    provider: str | None = None,
    model_name: str | None = None,
    temperature: float | None = None,
    parallel: bool | None = None,
):
    """Build the HiveMind orchestration graph.

    Flow:
    orchestrate -> execute selected specialists -> review.
    """
    model = model or get_chat_model(provider=provider, model=model_name, temperature=temperature)
    tools = get_builtin_tools()
    orchestrator = OrchestratorAgent(model)
    specialists = {
        "research": ResearchAgent(model, tools=tools),
        "coding": CodingAgent(model, tools=tools),
        "analysis": AnalysisAgent(model, tools=tools),
    }
    reviewer = ReviewerAgent(model)
    timings: dict[str, float] = {}
    parallel_exec = settings.hivemind_parallel_specialists if parallel is None else parallel

    def orchestrate(state: HiveMindState) -> HiveMindState:
        with timed(timings, "orchestrator"):
            plan = orchestrator.plan(state["request"])
        return {"plan": plan, "agent_timings_ms": dict(timings)}

    def execute_specialists(state: HiveMindState) -> HiveMindState:
        plan = state["plan"]
        updates: HiveMindState = {}
        context = _build_context(state)
        # preserve orchestrator order but run each role once
        selected_tasks: list[tuple[str, Any, str]] = []
        seen: set[str] = set()
        for task in plan.tasks:
            if task.agent in seen or task.agent not in specialists:
                continue
            seen.add(task.agent)
            selected_tasks.append((task.agent, specialists[task.agent], task.instruction))

        def _execute_one(item: tuple[str, Any, str]) -> tuple[str, str, dict[str, float]]:
            role, agent, instruction = item
            local_timings: dict[str, float] = {}
            with timed(local_timings, role):
                output = agent.run(instruction, context=context)
            return role, output, local_timings

        if parallel_exec and len(selected_tasks) > 1:
            with ThreadPoolExecutor(max_workers=len(selected_tasks)) as pool:
                executed = list(pool.map(_execute_one, selected_tasks))
        else:
            executed = [_execute_one(item) for item in selected_tasks]

        for role, output, local_timings in executed:
            timings.update(local_timings)
            if role == "research":
                updates["research_output"] = output
            elif role == "coding":
                updates["coding_output"] = output
            elif role == "analysis":
                updates["analysis_output"] = output
        updates["agent_timings_ms"] = dict(timings)
        return updates

    def run_review(state: HiveMindState) -> HiveMindState:
        plan = state["plan"]
        outputs = {
            "research": state.get("research_output", ""),
            "coding": state.get("coding_output", ""),
            "analysis": state.get("analysis_output", ""),
        }
        context = _build_context(state)
        with timed(timings, "reviewer"):
            final = reviewer.review(
                request=state["request"],
                outputs=outputs,
                final_instruction=plan.final_instruction,
                context=context,
            )
        return {"review_output": final, "final_response": final, "agent_timings_ms": dict(timings)}

    graph = StateGraph(HiveMindState)
    graph.add_node("orchestrate", orchestrate)
    graph.add_node("execute_specialists", execute_specialists)
    graph.add_node("review", run_review)

    graph.add_edge(START, "orchestrate")
    graph.add_edge("orchestrate", "execute_specialists")
    graph.add_edge("execute_specialists", "review")
    graph.add_edge("review", END)

    return graph.compile()


def _plan_only(
    request: str,
    *,
    model=None,
    provider: str | None = None,
    model_name: str | None = None,
    temperature: float | None = None,
) -> HiveMindState:
    model = model or get_chat_model(provider=provider, model=model_name, temperature=temperature)
    orchestrator = OrchestratorAgent(model)
    start = perf_counter()
    timings: dict[str, float] = {}
    with timed(timings, "orchestrator"):
        plan = orchestrator.plan(request)
    selected_agents = []
    seen: set[str] = set()
    for task in plan.tasks:
        if task.agent in seen:
            continue
        seen.add(task.agent)
        selected_agents.append(task.agent)
    return {
        "request": request,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_id": new_run_id(),
        "duration_ms": elapsed_ms(start),
        "agent_timings_ms": timings,
        "plan": plan,
        "selected_agents": selected_agents,
        "provider": (provider or settings.hivemind_provider),
        "model_name": (model_name or settings.hivemind_model),
        "dry_run": True,
        "final_response": "",
    }


def run_hivemind(
    request: str,
    *,
    model=None,
    provider: str | None = None,
    model_name: str | None = None,
    temperature: float | None = None,
    use_memory: bool | None = None,
    session_id: str | None = None,
    dry_run: bool = False,
    parallel: bool | None = None,
    return_state: bool = False,
) -> str | HiveMindState:
    """Run the HiveMind graph for a single user request.

    When `return_state` is True, returns the full final graph state.
    """
    memory_enabled = settings.hivemind_memory_enabled if use_memory is None else use_memory
    run_id = new_run_id()
    start = perf_counter()

    if dry_run:
        result = _plan_only(
            request,
            model=model,
            provider=provider,
            model_name=model_name,
            temperature=temperature,
        )
        result["session_id"] = session_id or ""
        if return_state:
            return result
        return ""

    memory_context = ""
    if memory_enabled:
        store = JSONLMemoryStore(settings.hivemind_memory_path)
        memory_context = store.recent_context(
            limit=max(0, settings.hivemind_memory_max_runs),
            session_id=session_id,
        )

    app = build_hivemind_graph(
        model=model,
        provider=provider,
        model_name=model_name,
        temperature=temperature,
        parallel=parallel,
    )
    result = app.invoke(
        {
            "request": request,
            "memory_context": memory_context,
            "session_id": session_id or "",
        }
    )

    # attach run metadata for callers/CLI JSON output
    result["timestamp"] = datetime.now(timezone.utc).isoformat()
    result["run_id"] = run_id
    result["duration_ms"] = elapsed_ms(start)
    result["provider"] = (provider or settings.hivemind_provider)
    result["model_name"] = (model_name or settings.hivemind_model)
    result["parallel"] = settings.hivemind_parallel_specialists if parallel is None else parallel
    if temperature is not None:
        result["temperature"] = temperature
    plan = result.get("plan")
    if plan is not None:
        selected = []
        seen: set[str] = set()
        for task in plan.tasks:
            if task.agent in seen:
                continue
            seen.add(task.agent)
            selected.append(task.agent)
        result["selected_agents"] = selected

    if memory_enabled:
        # persist only successful final responses
        if result.get("final_response"):
            store = JSONLMemoryStore(settings.hivemind_memory_path)
            store.append(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "run_id": run_id,
                    "duration_ms": result.get("duration_ms"),
                    "agent_timings_ms": result.get("agent_timings_ms", {}),
                    "parallel": result.get("parallel", False),
                    "session_id": session_id,
                    "mode": "orchestrated",
                    "provider": result.get("provider"),
                    "model": result.get("model_name"),
                    "request": request,
                    "plan": plan.model_dump() if plan is not None and hasattr(plan, "model_dump") else None,
                    "selected_agents": result.get("selected_agents", []),
                    "research_output": result.get("research_output", ""),
                    "coding_output": result.get("coding_output", ""),
                    "analysis_output": result.get("analysis_output", ""),
                    "final_response": result.get("final_response", ""),
                }
            )

    if return_state:
        return result
    return (result.get("final_response") or "").strip()
