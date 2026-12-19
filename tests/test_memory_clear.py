from __future__ import annotations

from hivemind.memory import JSONLMemoryStore


def test_clear_session_only(tmp_path):
    store = JSONLMemoryStore(tmp_path / "memory.jsonl")
    store.append({"session_id": "s1", "request": "r1", "final_response": "a1"})
    store.append({"session_id": "s2", "request": "r2", "final_response": "a2"})
    store.append({"session_id": "s1", "request": "r3", "final_response": "a3"})

    deleted = store.clear(session_id="s1")

    assert deleted == 2
    assert [r["request"] for r in store.load()] == ["r2"]
    assert store.list_sessions() == ["s2"]


def test_clear_all_memory(tmp_path):
    store = JSONLMemoryStore(tmp_path / "memory.jsonl")
    store.append({"session_id": "s1", "request": "r1", "final_response": "a1"})
    store.append({"session_id": "s2", "request": "r2", "final_response": "a2"})

    deleted = store.clear()

    assert deleted == 2
    assert store.load() == []
    assert store.list_sessions() == []
