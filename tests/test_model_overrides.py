from __future__ import annotations

from langchain_core.messages import AIMessage

from hivemind.graph.profile import run_profile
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
    def __init__(self, plan, content="ok"):
        self._plan = plan
        self._content = content

    def with_structured_output(self, _schema):
        return FakePlannerModel(self._plan)

    def invoke(self, _messages):
        return AIMessage(content=self._content)


def test_run_profile_accepts_model_overrides_without_real_provider(tmp_path, monkeypatch):
    monkeypatch.setattr("hivemind.graph.profile.settings.hivemind_memory_enabled", False)
    model = FakeChatModel(plan=None, content="profile override ok")
    out = run_profile(
        "hi",
        profile="content_creator",
        model=model,
        provider="anthropic",
        model_name="fake-model",
        temperature=0.1,
        use_memory=False,
        return_state=True,
    )
    assert out["final_response"] == "profile override ok"
    assert out["provider"] == "anthropic"
    assert out["model_name"] == "fake-model"


def test_run_hivemind_accepts_model_overrides_without_real_provider(tmp_path, monkeypatch):
    monkeypatch.setattr("hivemind.graph.workflow.settings.hivemind_memory_enabled", False)
    plan = OrchestratorPlan(summary="s", tasks=[AgentTask(agent="research", instruction="r")], final_instruction="f")
    model = FakeChatModel(plan=plan, content="FINAL")
    out = run_hivemind(
        "hi",
        model=model,
        provider="anthropic",
        model_name="fake-model",
        temperature=0.1,
        use_memory=False,
        return_state=True,
    )
    assert out["final_response"] == "FINAL"
    assert out["provider"] == "anthropic"
    assert out["model_name"] == "fake-model"
