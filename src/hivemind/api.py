from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import PlainTextResponse, Response
from pydantic import BaseModel, Field

from hivemind import __version__
from hivemind.config import settings
from hivemind.graph import run_hivemind, run_profile
from hivemind.memory import JSONLMemoryStore
from hivemind.memory.jsonl import render_history
from hivemind.prompts.catalog import get_profile_prompt, list_profiles
from hivemind.tools import describe_builtin_tool, list_builtin_tools


class RunRequest(BaseModel):
    request: str = Field(min_length=1)
    use_memory: bool = True
    include_plan: bool = False
    session_id: str | None = None
    profile: str | None = None
    provider: str | None = None
    model: str | None = None
    temperature: float | None = None
    dry_run: bool = False
    parallel: bool | None = None


class RunResponse(BaseModel):
    final_response: str
    run_id: str | None = None
    duration_ms: float | None = None
    agent_timings_ms: dict[str, float] | None = None
    parallel: bool | None = None
    session_id: str | None = None
    profile: str | None = None
    provider: str | None = None
    model: str | None = None
    selected_agents: list[str] | None = None
    plan: dict | None = None


class SessionSummary(BaseModel):
    session_id: str
    record_count: int
    first_timestamp: str | None = None
    last_timestamp: str | None = None


class SessionsResponse(BaseModel):
    sessions: list[SessionSummary]


class HistoryResponse(BaseModel):
    session_id: str | None
    records: list[dict[str, Any]]


class ProfilesResponse(BaseModel):
    profiles: list[str]


class ToolsResponse(BaseModel):
    tools: list[str]


class ClearMemoryResponse(BaseModel):
    deleted: int
    session_id: str | None = None


app = FastAPI(title="HiveMind", version=__version__)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/config")
def config() -> dict[str, object]:
    return settings.safe_dict()


@app.post("/run", response_model=RunResponse)
def run(req: RunRequest) -> RunResponse:
    if req.profile:
        if req.dry_run:
            raise HTTPException(status_code=400, detail="dry_run is only supported for orchestrated runs (no profile).")
        result = run_profile(
            req.request,
            profile=req.profile,
            provider=req.provider,
            model_name=req.model,
            temperature=req.temperature,
            use_memory=req.use_memory,
            session_id=req.session_id,
            return_state=True,
        )
        return RunResponse(
            final_response=(result.get("final_response") or "").strip(),
            run_id=result.get("run_id"),
            duration_ms=result.get("duration_ms"),
            agent_timings_ms=result.get("agent_timings_ms"),
            parallel=result.get("parallel", settings.hivemind_parallel_specialists),
            session_id=req.session_id,
            profile=req.profile,
            provider=result.get("provider"),
            model=result.get("model_name"),
            selected_agents=None,
            plan=None,
        )

    result = run_hivemind(
        req.request,
        provider=req.provider,
        model_name=req.model,
        temperature=req.temperature,
        use_memory=req.use_memory,
        session_id=req.session_id,
        dry_run=req.dry_run,
        parallel=req.parallel,
        return_state=True,
    )
    plan = result.get("plan")
    return RunResponse(
        final_response=(result.get("final_response") or "").strip(),
        run_id=result.get("run_id"),
        duration_ms=result.get("duration_ms"),
        agent_timings_ms=result.get("agent_timings_ms"),
        parallel=result.get("parallel", settings.hivemind_parallel_specialists),
        session_id=req.session_id,
        profile=None,
        provider=result.get("provider"),
        model=result.get("model_name"),
        selected_agents=result.get("selected_agents"),
        plan=plan.model_dump() if req.include_plan and plan is not None and hasattr(plan, "model_dump") else None,
    )


@app.get("/sessions", response_model=SessionsResponse)
def list_sessions() -> SessionsResponse:
    store = JSONLMemoryStore(settings.hivemind_memory_path)
    return SessionsResponse(sessions=store.list_session_summaries())


@app.get("/history")
def get_history(
    session_id: str | None = Query(default=None),
    limit: int = Query(default=20, ge=0),
    format: str = Query(default="json", pattern="^(json|markdown)$"),
):
    store = JSONLMemoryStore(settings.hivemind_memory_path)
    records = store.load(limit=limit, session_id=session_id)
    if format == "markdown":
        return PlainTextResponse(render_history(records, format="markdown", session_id=session_id), media_type="text/markdown")
    return HistoryResponse(session_id=session_id, records=records)


@app.get("/history/export")
def export_history(
    session_id: str | None = Query(default=None),
    limit: int = Query(default=0, ge=0),
    format: str = Query(default="markdown", pattern="^(json|markdown)$"),
) -> Response:
    """Download history as a file attachment (all records by default)."""
    store = JSONLMemoryStore(settings.hivemind_memory_path)
    records = store.load(limit=limit, session_id=session_id)
    content = render_history(records, format=format, session_id=session_id)
    ext = "md" if format == "markdown" else "json"
    media_type = "text/markdown" if format == "markdown" else "application/json"
    filename = f"hivemind-history.{ext}"
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/profiles", response_model=ProfilesResponse)
def profiles() -> ProfilesResponse:
    return ProfilesResponse(profiles=list_profiles())


@app.get("/profiles/{name}")
def profile_detail(name: str) -> dict[str, str]:
    try:
        prompt = get_profile_prompt(name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"name": name, "prompt": prompt}


@app.get("/tools", response_model=ToolsResponse)
def tools() -> ToolsResponse:
    return ToolsResponse(tools=list_builtin_tools())


@app.get("/tools/{name}")
def tool_detail(name: str) -> dict[str, Any]:
    details = describe_builtin_tool(name)
    if details is None:
        raise HTTPException(status_code=404, detail=f"Unknown builtin tool '{name}'.")
    return details


@app.delete("/history", response_model=ClearMemoryResponse)
def clear_history(session_id: str | None = Query(default=None)) -> ClearMemoryResponse:
    store = JSONLMemoryStore(settings.hivemind_memory_path)
    deleted = store.clear(session_id=session_id)
    return ClearMemoryResponse(deleted=deleted, session_id=session_id)
