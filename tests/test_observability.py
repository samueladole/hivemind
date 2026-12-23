from __future__ import annotations

import json

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from hivemind import api, main
from hivemind.graph.profile import run_profile
from hivemind.graph.workflow import run_hivemind
from hivemind.memory import JSONLMemoryStore
from hivemind.memory.jsonl import render_history_markdown
from hivemind.schema import AgentTask, OrchestratorPlan
from test_workflow import FakeChatModel


def test_run_hivemind_records_run_trace(tmp_path, monkeypatch):
    monkeypatch.setattr("hivemind.graph.workflow.settings.hivemind_memory_enabled", True)
    monkeypatch.setattr("hivemind.graph.workflow.settings.hivemind_memory_path", str(tmp_path / "memory.jsonl"))

    plan = OrchestratorPlan(
        summary="s",
        tasks=[AgentTask(agent="research", instruction="r")],
        final_instruction="f",
    )
    model = FakeChatModel(plan, {"research": "R", "reviewer": "FINAL"})
    result = run_hivemind("hello", model=model, return_state=True)

    assert len(result["run_id"]) == 12
    assert result["duration_ms"] >= 0
    assert set(result["agent_timings_ms"]) == {"orchestrator", "research", "reviewer"}
    assert all(v >= 0 for v in result["agent_timings_ms"].values())

    record = JSONLMemoryStore(tmp_path / "memory.jsonl").load()[0]
    assert record["run_id"] == result["run_id"]
    assert record["duration_ms"] == result["duration_ms"]
    assert record["agent_timings_ms"] == result["agent_timings_ms"]


def test_run_profile_records_run_trace(tmp_path, monkeypatch):
    monkeypatch.setattr("hivemind.graph.profile.settings.hivemind_memory_enabled", True)
    monkeypatch.setattr("hivemind.graph.profile.settings.hivemind_memory_path", str(tmp_path / "memory.jsonl"))

    class FakeModel:
        def invoke(self, _messages):
            return AIMessage(content="profile answer")

    result = run_profile("draft", profile="developer", model=FakeModel(), return_state=True)
    assert len(result["run_id"]) == 12
    assert result["duration_ms"] >= 0
    assert "developer" in result["agent_timings_ms"]

    record = JSONLMemoryStore(tmp_path / "memory.jsonl").load()[0]
    assert record["run_id"] == result["run_id"]
    assert record["agent_timings_ms"] == result["agent_timings_ms"]


def test_cli_json_and_api_run_expose_trace(monkeypatch, capsys):
    trace = {
        "request": "hello",
        "run_id": "abc123def456",
        "timestamp": "2026-01-01T00:00:00Z",
        "duration_ms": 12.5,
        "agent_timings_ms": {"orchestrator": 1.0, "reviewer": 2.0},
        "final_response": "done",
        "provider": "openai",
        "model_name": "gpt-test",
        "selected_agents": [],
    }
    monkeypatch.setattr(main, "run_hivemind", lambda *a, **kw: dict(trace))
    assert main.main(["--json", "--no-memory", "hello"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["run_id"] == "abc123def456"
    assert payload["duration_ms"] == 12.5
    assert payload["agent_timings_ms"] == trace["agent_timings_ms"]

    monkeypatch.setattr(main, "run_hivemind", lambda *a, **kw: dict(trace, dry_run=True))
    assert main.main(["--dry-run", "hello"]) == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["dry_run"] is True
    assert dry_payload["run_id"] == "abc123def456"
    assert dry_payload["duration_ms"] == 12.5

    monkeypatch.setattr(api, "run_hivemind", lambda *a, **kw: dict(trace))
    client = TestClient(api.app)
    res = client.post("/run", json={"request": "hello", "use_memory": False})
    assert res.status_code == 200
    assert res.json()["run_id"] == "abc123def456"
    assert res.json()["duration_ms"] == 12.5
    assert res.json()["agent_timings_ms"] == trace["agent_timings_ms"]


def test_markdown_history_shows_run_trace():
    md = render_history_markdown(
        [
            {
                "run_id": "abc123def456",
                "duration_ms": 12.5,
                "request": "hi",
                "final_response": "hello",
            }
        ]
    )
    assert "Run: `abc123def456`" in md
    assert "Duration: 12.5 ms" in md
