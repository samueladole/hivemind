from __future__ import annotations

from langchain_core.messages import AIMessage

from hivemind.graph.profile import run_profile
from hivemind.memory import JSONLMemoryStore


class FakeModel:
    def __init__(self):
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return AIMessage(content="profile answer")


def test_run_profile_uses_profile_prompt_and_persists_memory(tmp_path, monkeypatch):
    monkeypatch.setattr("hivemind.graph.profile.settings.hivemind_memory_enabled", True)
    monkeypatch.setattr("hivemind.graph.profile.settings.hivemind_memory_path", str(tmp_path / "memory.jsonl"))
    monkeypatch.setattr("hivemind.graph.profile.settings.hivemind_memory_max_runs", 3)

    model = FakeModel()
    result = run_profile(
        "Draft a launch plan",
        profile="content_creator",
        model=model,
        session_id="s1",
        return_state=True,
    )

    assert result["final_response"] == "profile answer"
    assert result["profile"] == "content_creator"
    system_text = model.messages[0].content
    assert "Expert Content Creator" in system_text

    records = JSONLMemoryStore(tmp_path / "memory.jsonl").load()
    assert len(records) == 1
    assert records[0]["mode"] == "profile"
    assert records[0]["profile"] == "content_creator"
