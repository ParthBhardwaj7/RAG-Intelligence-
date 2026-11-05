"""Tracing helpers for EvalForge W3C traceparent and Langfuse integration."""

from __future__ import annotations

from typing import Any
from fastapi import Request, Response


def extract_traceparent(request: Request) -> str | None:
    """Extract W3C traceparent header if present."""
    return request.headers.get("traceparent")


def inject_langfuse_headers(response: Response, trace_id: str | None) -> None:
    """Inject Langfuse and distributed trace ID into response headers."""
    if trace_id:
        response.headers["x-langfuse-trace-id"] = trace_id
        response.headers["x-trace-id"] = trace_id
