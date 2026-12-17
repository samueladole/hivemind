from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from hivemind.graph import run_hivemind


class RunRequest(BaseModel):
    request: str = Field(min_length=1)
    use_memory: bool = True
    include_plan: bool = False
    session_id: str | None = None


class RunResponse(BaseModel):
    final_response: str
    session_id: str | None = None
    plan: dict | None = None


app = FastAPI(title="HiveMind", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/run", response_model=RunResponse)
def run(req: RunRequest) -> RunResponse:
    result = run_hivemind(
        req.request,
        use_memory=req.use_memory,
        session_id=req.session_id,
        return_state=True,
    )
    plan = result.get("plan")
    return RunResponse(
        final_response=(result.get("final_response") or "").strip(),
        session_id=req.session_id,
        plan=plan.model_dump() if req.include_plan and plan is not None and hasattr(plan, "model_dump") else None,
    )
