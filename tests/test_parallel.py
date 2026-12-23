from __future__ import annotations

import json
import threading
import time

from fastapi.testclient import TestClient

from hivemind import api, main
from hivemind.config.settings import Settings
from hivemind.graph.workflow import run_hivemind
from hivemind.schema import AgentTask, OrchestratorPlan
from test_workflow import FakeChatModel


class ConcurrencyModel(FakeChatModel):
    def __init__(self, plan, responses):
        super().__init__(plan, responses)
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def invoke(self, messages):
        system = messages[0].content if messages else ""
        if "HiveMind Research agent" in system or "HiveMind Coding agent" in system:
            with self.lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            try:
                time.sleep(0.05)
            finally:
                with self.lock:
                    self.active -= 1
        return super().invoke(messages)


def _plan():
    return OrchestratorPlan(
        summary="two specialists",
        tasks=[
            AgentTask(agent="research", instruction="R"),
            AgentTask(agent="coding", instruction="C"),
        ],
        final_instruction="Combine.",
    )


def test_parallel_executes_specialists_concurrently(monkeypatch, tmp_path):
    monkeypatch.setattr("hivemind.graph.workflow.settings.hivemind_memory_enabled", True)
    monkeypatch.setattr("hivemind.graph.workflow.settings.hivemind_memory_path", str(tmp_path / "memory.jsonl"))

    model = ConcurrencyModel(_plan(), {"research": "R_OUT", "coding": "C_OUT", "reviewer": "FINAL"})
    result = run_hivemind("hello", model=model, parallel=True, return_state=True)

    assert model.max_active == 2
    assert result["research_output"] == "R_OUT"
    assert result["coding_output"] == "C_OUT"
    assert result["final_response"] == "FINAL"
    assert set(result["agent_timings_ms"]) == {"orchestrator", "research", "coding", "reviewer"}
    assert result["parallel"] is True

    record = json.loads((tmp_path / "memory.jsonl").read_text(encoding="utf-8").strip())
    assert record["parallel"] is True
    assert set(record["agent_timings_ms"]) == {"orchestrator", "research", "coding", "reviewer"}


def test_sequential_executes_specialists_one_at_a_time():
    model = ConcurrencyModel(_plan(), {"research": "R_OUT", "coding": "C_OUT", "reviewer": "FINAL"})
    result = run_hivemind("hello", model=model, parallel=False, return_state=True)

    assert model.max_active == 1
    assert result["parallel"] is False
    assert result["final_response"] == "FINAL"


def test_parallel_setting_from_env(monkeypatch):
    monkeypatch.setenv("HIVEMIND_PARALLEL_SPECIALISTS", "true")
    s = Settings()
    assert s.hivemind_parallel_specialists is True
    assert s.safe_dict()["parallel_specialists"] is True


def test_cli_parallel_flags(monkeypatch, capsys):
    captured = {}

    def fake_run(request, **kwargs):
        captured.update(kwargs)
        return {
            "request": request,
            "final_response": "ok",
            "parallel": kwargs.get("parallel"),
            "timestamp": "2026-01-01T00:00:00Z",
            "run_id": "abc",
            "duration_ms": 1.0,
            "agent_timings_ms": {},
            "provider": "openai",
            "model_name": "gpt-test",
            "selected_agents": [],
        }

    monkeypatch.setattr(main, "run_hivemind", fake_run)
    assert main.main(["--json", "--parallel", "hello"]) == 0
    assert captured["parallel"] is True
    assert json.loads(capsys.readouterr().out)["parallel"] is True

    assert main.main(["--json", "--sequential", "hello"]) == 0
    assert captured["parallel"] is False

    assert main.main(["--json", "hello"]) == 0
    assert captured["parallel"] is None


def test_api_parallel_option(monkeypatch):
    captured = {}

    def fake_run(request, **kwargs):
        captured.update(kwargs)
        return {
            "request": request,
            "final_response": "ok",
            "parallel": kwargs.get("parallel"),
            "run_id": "abc",
            "duration_ms": 1.0,
            "agent_timings_ms": {},
            "provider": "openai",
            "model_name": "gpt-test",
            "selected_agents": [],
        }

    monkeypatch.setattr(api, "run_hivemind", fake_run)
    client = TestClient(api.app)
    res = client.post("/run", json={"request": "hello", "use_memory": False, "parallel": True})
    assert res.status_code == 200
    assert captured["parallel"] is True
    assert res.json()["parallel"] is True
