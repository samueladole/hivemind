from __future__ import annotations

from hivemind.memory.jsonl import JSONLMemoryStore


def test_session_summaries_include_counts_and_timestamps(tmp_path):
    path = tmp_path / "memory.jsonl"
    store = JSONLMemoryStore(path)
    store.append({"session_id": "s1", "timestamp": "2026-01-01T00:00:00Z", "request": "a", "final_response": "b"})
    store.append({"session_id": "s2", "timestamp": "2026-01-01T01:00:00Z", "request": "c", "final_response": "d"})
    store.append({"session_id": "s1", "timestamp": "2026-01-01T02:00:00Z", "request": "e", "final_response": "f"})

    summaries = store.list_session_summaries()
    assert summaries == [
        {
            "session_id": "s1",
            "record_count": 2,
            "first_timestamp": "2026-01-01T00:00:00Z",
            "last_timestamp": "2026-01-01T02:00:00Z",
        },
        {
            "session_id": "s2",
            "record_count": 1,
            "first_timestamp": "2026-01-01T01:00:00Z",
            "last_timestamp": "2026-01-01T01:00:00Z",
        },
    ]
