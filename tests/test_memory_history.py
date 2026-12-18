from __future__ import annotations

from hivemind.memory import JSONLMemoryStore


def test_jsonl_store_list_sessions_and_filter_history(tmp_path):
    store = JSONLMemoryStore(tmp_path / "memory.jsonl")
    store.append({"session_id": "s1", "request": "r1", "final_response": "a1"})
    store.append({"session_id": "s2", "request": "r2", "final_response": "a2"})
    store.append({"session_id": "s1", "request": "r3", "final_response": "a3"})

    assert store.list_sessions() == ["s1", "s2"]
    assert [r["request"] for r in store.load(session_id="s1")] == ["r1", "r3"]
    assert [r["request"] for r in store.load(session_id="s2")] == ["r2"]
    assert [r["request"] for r in store.load(limit=2)] == ["r2", "r3"]
