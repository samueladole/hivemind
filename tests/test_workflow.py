from __future__ import annotations

from langchain_core.messages import AIMessage

from hivemind.graph.workflow import build_hivemind_graph
from hivemind.schema import AgentTask, OrchestratorPlan


class FakePlannerModel:
    """Minimal fake model that supports structured planning + chat invoke."""

    def __init__(self, plan: OrchestratorPlan):
        self._plan = plan

    def with_structured_output(self, _schema):
        return self

    def invoke(self, _messages):
        return self._plan


class FakeChatModel:
    """Fake chat model that returns canned agent outputs."""

    def __init__(self, plan: OrchestratorPlan, responses: dict[str, str]):
        self._plan = plan
        self._responses = responses

    def with_structured_output(self, _schema):
        return FakePlannerModel(self._plan)

    def invoke(self, messages):
        system = messages[0].content if messages else ""
        if "HiveMind Research agent" in system:
            key = "research"
        elif "HiveMind Coding agent" in system:
            key = "coding"
        elif "HiveMind Analysis agent" in system:
            key = "analysis"
        elif "HiveMind Reviewer agent" in system:
            key = "reviewer"
        else:
            key = "default"
        return AIMessage(content=self._responses.get(key, f"{key}:ok"))


def test_graph_runs_selected_specialists_and_reviews():
    plan = OrchestratorPlan(
        summary="Build a small API",
        tasks=[
            AgentTask(agent="research", instruction="Find key considerations."),
            AgentTask(agent="coding", instruction="Draft an example endpoint."),
        ],
        final_instruction="Combine into a concise answer.",
    )
    model = FakeChatModel(
        plan,
        {
            "research": "Research output",
            "coding": "Coding output",
            "reviewer": "Final reviewed answer",
        },
    )

    app = build_hivemind_graph(model=model)
    result = app.invoke({"request": "How do I build a small API?"})

    assert result["plan"].summary == "Build a small API"
    assert result["research_output"] == "Research output"
    assert result["coding_output"] == "Coding output"
    assert "analysis_output" not in result
    assert result["final_response"] == "Final reviewed answer"
