from __future__ import annotations

from typing import Literal, TypedDict

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field


Role = Literal["orchestrator", "research", "coding", "analysis", "reviewer"]


class AgentTask(BaseModel):
    """A task assigned to a specialist agent."""

    agent: Role
    instruction: str


class OrchestratorPlan(BaseModel):
    """Structured routing decision from the orchestrator."""

    summary: str = Field(description="Short restatement of the user's goal.")
    tasks: list[AgentTask] = Field(default_factory=list)
    final_instruction: str = Field(
        default="Synthesize the worker outputs into a clear, direct answer for the user."
    )


class HiveMindState(TypedDict, total=False):
    """Shared LangGraph state for a HiveMind run."""

    request: str
    session_id: str
    run_id: str
    duration_ms: float
    agent_timings_ms: dict[str, float]
    memory_context: str
    messages: list[BaseMessage]
    plan: OrchestratorPlan
    research_output: str
    coding_output: str
    analysis_output: str
    review_output: str
    final_response: str
