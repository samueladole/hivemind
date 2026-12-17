from __future__ import annotations

from langchain_core.messages import AIMessage

from hivemind.graph.workflow import run_hivemind
from hivemind.memory import JSONLMemoryStore
from hivemind.schema import AgentTask, OrchestratorPlan


class FakePlannerModel:
    def __init__(self, plan):
        self._plan = plan

    def with_structured_output(self, _schema):
        return self

    def invoke(self, _messages):
        return self._plan


class FakeChatModel:
    def __init__(self, plan, responses):
        self._plan = plan
        self._responses = responses
        self.calls = []

    def with_structured_output(self, _schema):
        return FakePlannerModel(self._plan)

    def invoke(self, messages):
        self.calls.append(list(messages))
        system = messages[0].content if messages else ""
        key = "default"
        for name in ("Research", "Coding", "Analysis", "Reviewer"):
            if f"HiveMind {name} agent" in system:
                key = name.lower()
                break
        return AIMessage(content=self._responses.get(key, f"{key}:ok"))


def test_memory_is_scoped_by_session_id(tmp_path, monkeypatch):
    monkeypatch.setattr("hivemind.graph.workflow.settings.hivemind_memory_enabled", True)
    monkeypatch.setattr("hivemind.graph.workflow.settings.hivemind_memory_path", str(tmp_path / "memory.jsonl"))
    monkeypatch.setattr("hivemind.graph.workflow.settings.hivemind_memory_max_runs", 5)

    plan = OrchestratorPlan(summary="s", tasks=[AgentTask(agent="research", instruction="r")], final_instruction="f")

    m1 = FakeChatModel(plan, {"research": "RA", "reviewer": "FA"})
    run_hivemind("hello-a", model=m1, session_id="a", return_state=True)

    m2 = FakeChatModel(plan, {"research": "RB", "reviewer": "FB"})
    run_hivemind("hello-b", model=m2, session_id="b", return_state=True)

    # same session sees its own history
    m3 = FakeChatModel(plan, {"research": "RA2", "reviewer": "FA2"})
    run_hivemind("follow-a", model=m3, session_id="a", return_state=True)
    seen_a = "\n".join(str(msg.content) for call in m3.calls for msg in call)
    assert "User: hello-a" in seen_a
    assert "User: hello-b" not in seen_a

    # different session sees only its own history
    m4 = FakeChatModel(plan, {"research": "RB2", "reviewer": "FB2"})
    run_hivemind("follow-b", model=m4, session_id="b", return_state=True)
    seen_b = "\n".join(str(msg.content) for call in m4.calls for msg in call)
    assert "User: hello-b" in seen_b
    assert "User: hello-a" not in seen_b

    store = JSONLMemoryStore(tmp_path / "memory.jsonl")
    assert len(store.load(session_id="a")) == 2
    assert len(store.load(session_id="b")) == 2
