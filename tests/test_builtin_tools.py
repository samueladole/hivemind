from __future__ import annotations

import json

from fastapi.testclient import TestClient

from hivemind import api, main
from hivemind.tools import (
    describe_builtin_tool,
    get_builtin_tools,
    json_get,
    list_builtin_tools,
    text_stats,
)


def test_text_stats_counts():
    result = json.loads(text_stats.invoke({"text": "Hello world.\nSecond line!"}))
    assert result == {"characters": 25, "words": 4, "lines": 2, "sentences": 2}


def test_json_get_extracts_nested_values_and_handles_errors():
    doc = json.dumps({"users": [{"name": "Ada"}, {"name": "Grace"}], "count": 2})
    assert json.loads(json_get.invoke({"json_text": doc, "path": "users.1.name"})) == "Grace"
    assert json.loads(json_get.invoke({"json_text": doc, "path": "count"})) == 2
    assert json.loads(json_get.invoke({"json_text": doc, "path": ""})) == json.loads(doc)
    assert json_get.invoke({"json_text": doc, "path": "users.9"}).startswith("Error:")
    assert json_get.invoke({"json_text": "not json", "path": ""}).startswith("Error:")


def test_builtin_tool_catalog():
    assert list_builtin_tools() == ["calculator", "json_get", "text_stats", "utc_now"]
    assert len(get_builtin_tools()) == 4
    details = describe_builtin_tool("text_stats")
    assert details is not None
    assert details["name"] == "text_stats"
    assert "text" in details["args_schema"]["properties"]
    assert describe_builtin_tool("missing") is None


def test_cli_tool_inspection(monkeypatch, capsys):
    assert main.main(["--list-tools"]) == 0
    assert json.loads(capsys.readouterr().out) == list_builtin_tools()

    assert main.main(["--show-tool", "json_get"]) == 0
    details = json.loads(capsys.readouterr().out)
    assert details["name"] == "json_get"
    assert "path" in details["args_schema"]["properties"]

    assert main.main(["--show-tool", "unknown_tool"]) == 2
    assert "Unknown builtin tool" in capsys.readouterr().err


def test_api_tool_inspection():
    client = TestClient(api.app)
    res = client.get("/tools")
    assert res.status_code == 200
    assert res.json()["tools"] == list_builtin_tools()

    res = client.get("/tools/json_get")
    assert res.status_code == 200
    assert res.json()["name"] == "json_get"
    assert "path" in res.json()["args_schema"]["properties"]

    assert client.get("/tools/unknown_tool").status_code == 404
