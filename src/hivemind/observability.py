"""Lightweight run tracing helpers (run IDs and timing)."""

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from typing import Iterator


def new_run_id() -> str:
    """Return a short unique identifier for a run."""
    return uuid.uuid4().hex[:12]


def elapsed_ms(start: float) -> float:
    """Return elapsed milliseconds since `start` (perf_counter timestamp)."""
    return round((time.perf_counter() - start) * 1000, 2)


@contextmanager
def timed(timings: dict[str, float], name: str) -> Iterator[None]:
    """Record wall-clock milliseconds for a named step into `timings`."""
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[name] = elapsed_ms(start)
