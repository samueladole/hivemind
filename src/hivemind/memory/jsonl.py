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

    def _iter_records(self):
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    yield obj

    def _rewrite(self, records: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def load(self, limit: int | None = None, session_id: str | None = None) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for obj in self._iter_records():
            if session_id is not None and obj.get("session_id") != session_id:
                continue
            records.append(obj)
        if limit is None or limit <= 0:
            return records
        return records[-limit:]

    def list_sessions(self) -> list[str]:
        """Return session IDs that have stored records (in first-seen order)."""
        seen: set[str] = set()
        sessions: list[str] = []
        for obj in self._iter_records():
            sid = obj.get("session_id")
            if not isinstance(sid, str) or not sid:
                continue
            if sid not in seen:
                seen.add(sid)
                sessions.append(sid)
        return sessions

    def clear(self, session_id: str | None = None) -> int:
        """Delete records. If session_id is given, delete only that session.

        Returns the number of deleted records.
        """
        all_records = list(self._iter_records())
        if not all_records:
            return 0
        if session_id is None:
            if self.path.exists():
                self.path.unlink()
            return len(all_records)

        kept: list[dict[str, Any]] = []
        deleted = 0
        for rec in all_records:
            if rec.get("session_id") == session_id:
                deleted += 1
            else:
                kept.append(rec)
        if deleted:
            if kept:
                self._rewrite(kept)
            elif self.path.exists():
                self.path.unlink()
        return deleted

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
