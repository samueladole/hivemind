from __future__ import annotations

from hivemind.memory.jsonl import render_history_markdown


def test_render_history_markdown_includes_session_and_entries():
    md = render_history_markdown(
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "session_id": "s1",
                "mode": "orchestrated",
                "provider": "openai",
                "model": "gpt-test",
                "request": "hello",
                "final_response": "world",
                "selected_agents": ["research"],
            }
        ],
        session_id="s1",
    )
    assert "# HiveMind Session History" in md
    assert "`s1`" in md
    assert "### Request" in md
    assert "hello" in md
    assert "world" in md
    assert "Selected agents: research" in md
