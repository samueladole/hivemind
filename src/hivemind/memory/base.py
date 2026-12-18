from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class MemoryStore(ABC):
    """Interface for persisting HiveMind run records."""

    @abstractmethod
    def append(self, record: dict[str, Any]) -> None:
        """Persist a run record."""

    @abstractmethod
    def load(self, limit: int | None = None, session_id: str | None = None) -> list[dict[str, Any]]:
        """Load stored run records, newest-last."""

    def list_sessions(self) -> list[str]:
        """Return known session IDs. Stores without session support may return []."""
        return []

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
