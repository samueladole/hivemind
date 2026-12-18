from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .base import MemoryStore


class JSONLMemoryStore(MemoryStore):
    """Append-only JSONL memory store.

    This is intentionally simple/local for MVP persistence.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def append(self, record: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def load(self, limit: int | None = None, session_id: str | None = None) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        records: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                if session_id is not None and obj.get("session_id") != session_id:
                    continue
                records.append(obj)
        if limit is None or limit <= 0:
            return records
        return records[-limit:]

    def list_sessions(self) -> list[str]:
        """Return session IDs that have stored records (in first-seen order)."""
        if not self.path.exists():
            return []
        seen: set[str] = set()
        sessions: list[str] = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                sid = obj.get("session_id")
                if not isinstance(sid, str) or not sid:
                    continue
                if sid not in seen:
                    seen.add(sid)
                    sessions.append(sid)
        return sessions

    def recent_context(self, limit: int = 3, session_id: str | None = None) -> str:
        """Return a compact text summary of recent runs for prompt context."""
        records = self.load(limit=limit, session_id=session_id)
        if not records:
            return ""
        chunks: list[str] = []
        for rec in records:
            req = str(rec.get("request", "")).strip()
            resp = str(rec.get("final_response", "")).strip()
            if not req or not resp:
                continue
            chunks.append(f"User: {req}\nAssistant: {resp}")
        return "\n\n".join(chunks)
