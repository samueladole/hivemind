from __future__ import annotations

import json

from hivemind.main import main


def test_cli_json_output_monkeypatched(monkeypatch, capsys):
    def fake_run_hivemind(request, **kwargs):
        return {
            "request": request,
            "session_id": kwargs.get("session_id") or "",
            "provider": "openai",
            "model_name": "gpt-test",
            "selected_agents": ["research"],
            "plan": None,
            "final_response": "ok",
        }

    monkeypatch.setattr("hivemind.main.run_hivemind", fake_run_hivemind)
    code = main(["--json", "--session-id", "s1", "hello"])
    assert code == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["final_response"] == "ok"
    assert payload["session_id"] == "s1"
    assert payload["provider"] == "openai"
    assert payload["selected_agents"] == ["research"]


def test_cli_dry_run_json_monkeypatched(monkeypatch, capsys):
    class Plan:
        def model_dump(self):
            return {"summary": "s", "tasks": [{"agent": "research", "instruction": "r"}], "final_instruction": "f"}

    def fake_run_hivemind(request, **kwargs):
        assert kwargs["dry_run"] is True
        return {
            "request": request,
            "session_id": "s2",
            "provider": "openai",
            "model_name": "gpt-test",
            "selected_agents": ["research"],
            "plan": Plan(),
            "final_response": "",
        }

    monkeypatch.setattr("hivemind.main.run_hivemind", fake_run_hivemind)
    code = main(["--dry-run", "--session-id", "s2", "plan this"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["selected_agents"] == ["research"]
    assert payload["plan"]["summary"] == "s"
