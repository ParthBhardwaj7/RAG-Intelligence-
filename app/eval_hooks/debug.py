"""Debug payload builder for RAG query evaluation."""

from __future__ import annotations

from typing import Any


def build_debug_payload(
    *,
    retrieved_chunks: list[dict[str, Any]] | None = None,
    stage_timings: dict[str, float] | None = None,
    overrides_applied: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct structured debug metadata when include_debug=true."""
    return {
        "retrieved_chunks": retrieved_chunks or [],
        "stage_timings_ms": stage_timings or {},
        "overrides_applied": overrides_applied or {},
    }
