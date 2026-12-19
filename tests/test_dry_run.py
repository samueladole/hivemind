from __future__ import annotations

from langchain_core.messages import AIMessage

from hivemind.graph.workflow import run_hivemind
from hivemind.schema import AgentTask, OrchestratorPlan


class FakePlannerModel:
    def __init__(self, plan):
        self._plan = plan

    def with_structured_output(self, _schema):
        return self

    def invoke(self, _messages):
        return self._plan


class FakeChatModel:
    def __init__(self, plan, content="FINAL"):
        self._plan = plan
        self._content = content
        self.calls = 0

    def with_structured_output(self, _schema):
        return FakePlannerModel(self._plan)

    def invoke(self, _messages):
        self.calls += 1
        return AIMessage(content=self._content)


def test_dry_run_returns_plan_without_executing_specialists(monkeypatch):
    monkeypatch.setattr("hivemind.graph.workflow.settings.hivemind_memory_enabled", False)
    plan = OrchestratorPlan(
        summary="s",
        tasks=[AgentTask(agent="research", instruction="r"), AgentTask(agent="coding", instruction="c")],
        final_instruction="f",
    )
    model = FakeChatModel(plan=plan, content="SHOULD_NOT_RUN")
    result = run_hivemind("build something", model=model, dry_run=True, return_state=True)

    assert result["dry_run"] is True
    assert result["selected_agents"] == ["research", "coding"]
    assert result["final_response"] == ""
    # only the planner structured-output invoke path is used by our fake
    # (no specialist/reviewer chat invocations)
    assert model.calls == 0
