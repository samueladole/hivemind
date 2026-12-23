from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from hivemind import api, main
from hivemind.memory.jsonl import JSONLMemoryStore, render_history


def _seed(path, *, session_id="s1"):
    store = JSONLMemoryStore(path)
    store.append(
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "session_id": session_id,
            "mode": "orchestrated",
            "request": "hello",
            "final_response": "world",
        }
    )
    store.append(
        {
            "timestamp": "2026-01-01T01:00:00Z",
            "session_id": "s2",
            "mode": "profile",
            "profile": "developer",
            "request": "other",
            "final_response": "answer",
        }
    )


def test_render_history_formats():
    records = [{"session_id": "s1", "request": "hi", "final_response": "there"}]
    assert json.loads(render_history(records)) == records
    assert "# HiveMind History" in render_history(records, format="markdown")
    with pytest.raises(ValueError):
        render_history(records, format="yaml")


def test_cli_history_output_json_and_markdown(tmp_path, monkeypatch, capsys):
    memory = tmp_path / "memory.jsonl"
    _seed(memory)
    monkeypatch.setattr(main.settings, "hivemind_memory_path", str(memory))

    out_json = tmp_path / "exports" / "history.json"
    capsys.readouterr()
    assert main.main(["--history", "--session-id", "s1", "--output", str(out_json)]) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Wrote" in captured.err
    assert json.loads(out_json.read_text(encoding="utf-8"))[0]["request"] == "hello"

    out_md = tmp_path / "exports" / "history.md"
    assert main.main(["--history", "--history-format", "markdown", "--output", str(out_md)]) == 0
    md = out_md.read_text(encoding="utf-8")
    assert "# HiveMind History" in md
    assert "hello" in md
    assert "other" in md


def test_cli_config_output(tmp_path, monkeypatch, capsys):
    out = tmp_path / "config.json"
    assert main.main(["--config", "--output", str(out)]) == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert "provider" in payload
    assert "openai_api_key" not in payload
    assert capsys.readouterr().out == ""


def test_api_history_export_download(tmp_path, monkeypatch):
    memory = tmp_path / "memory.jsonl"
    _seed(memory)
    monkeypatch.setattr(api.settings, "hivemind_memory_path", str(memory))
    client = TestClient(api.app)

    res = client.get("/history/export", params={"session_id": "s1", "format": "json"})
    assert res.status_code == 200
    assert 'attachment; filename="hivemind-history.json"' in res.headers["content-disposition"]
    assert res.headers["content-type"].startswith("application/json")
    assert [r["request"] for r in res.json()] == ["hello"]

    res = client.get("/history/export", params={"format": "markdown"})
    assert res.status_code == 200
    assert 'attachment; filename="hivemind-history.md"' in res.headers["content-disposition"]
    assert "# HiveMind History" in res.text
    assert "hello" in res.text and "other" in res.text

    res = client.get("/history/export", params={"format": "xml"})
    assert res.status_code == 422
