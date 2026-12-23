from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .base import MemoryStore


def _short(text: Any, limit: int = 400) -> str:
    s = str(text or "").strip().replace("\r\n", "\n")
    if len(s) <= limit:
        return s
    return s[: limit - 3].rstrip() + "..."


def render_history_markdown(records: list[dict[str, Any]], *, session_id: str | None = None) -> str:
    """Render memory records as a readable markdown transcript."""
    title = "HiveMind Session History" if session_id else "HiveMind History"
    lines: list[str] = [f"# {title}", ""]
    if session_id:
        lines.append(f"- Session: `{session_id}`")
    lines.append(f"- Records: {len(records)}")
    lines.append("")
    if not records:
        lines.append("_No history found._")
        return "\n".join(lines)

    for i, rec in enumerate(records, start=1):
        ts = rec.get("timestamp", "")
        mode = rec.get("mode", "orchestrated")
        profile = rec.get("profile")
        provider = rec.get("provider")
        model = rec.get("model")
        req = str(rec.get("request", "")).strip()
        resp = str(rec.get("final_response", "")).strip()

        heading = f"## {i}. {mode}"
        if profile:
            heading += f" (`{profile}`)"
        lines.append(heading)
        if ts:
            lines.append(f"- Time: {ts}")
        if rec.get("run_id"):
            lines.append(f"- Run: `{rec.get('run_id')}`")
        duration = rec.get("duration_ms")
        if isinstance(duration, (int, float)):
            lines.append(f"- Duration: {duration} ms")
        if provider or model:
            lines.append(f"- Model: `{provider or 'unknown'}` / `{model or 'unknown'}`")
        if rec.get("session_id"):
            lines.append(f"- Session: `{rec.get('session_id')}`")
        lines.append("")
        lines.append("### Request")
        lines.append(req or "_(empty)_")
        lines.append("")
        lines.append("### Response")
        lines.append(resp or "_(empty)_")
        selected = rec.get("selected_agents")
        if isinstance(selected, list) and selected:
            lines.append("")
            lines.append(f"- Selected agents: {', '.join(str(x) for x in selected)}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_history(
    records: list[dict[str, Any]],
    *,
    format: str = "json",
    session_id: str | None = None,
) -> str:
    """Render history records as JSON or Markdown."""
    if format == "markdown":
        return render_history_markdown(records, session_id=session_id)
    if format == "json":
        return json.dumps(records, ensure_ascii=False, indent=2) + "\n"
    raise ValueError(f"Unknown history format '{format}'. Expected 'json' or 'markdown'.")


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

    def list_session_summaries(self) -> list[dict[str, Any]]:
        """Return per-session metadata (in first-seen order)."""
        summaries: list[dict[str, Any]] = []
        index: dict[str, int] = {}
        for obj in self._iter_records():
            sid = obj.get("session_id")
            if not isinstance(sid, str) or not sid:
                continue
            ts = obj.get("timestamp")
            if sid not in index:
                index[sid] = len(summaries)
                summaries.append(
                    {
                        "session_id": sid,
                        "record_count": 1,
                        "first_timestamp": ts,
                        "last_timestamp": ts,
                    }
                )
                continue
            entry = summaries[index[sid]]
            entry["record_count"] += 1
            if entry.get("first_timestamp") is None and ts is not None:
                entry["first_timestamp"] = ts
            if ts is not None:
                entry["last_timestamp"] = ts
        return summaries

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
