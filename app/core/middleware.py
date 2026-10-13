"""ASGI middleware: request IDs, structured access logs, security headers,
body-size limits, and Prometheus request metrics."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable

import structlog
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp

from app.core.security import new_request_id
from app.infrastructure.observability.metrics import (
    REQUESTS_IN_PROGRESS,
    record_request,
)

logger = structlog.stdlib.get_logger("api.access")

_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Cache-Control": "no-store",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Assigns a request id, logs structured access records, and enforces the
    global request body size limit."""

    def __init__(self, app: ASGIApp, *, max_body_bytes: int, trusted_hop_headers: bool = True) -> None:
        super().__init__(app)
        self.max_body_bytes = max_body_bytes

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        request_id = request.headers.get("x-request-id") or new_request_id()
        # Only accept client-supplied request ids that look sane.
        if not request_id.replace("-", "").replace("_", "").isalnum() or len(request_id) > 64:
            request_id = new_request_id()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        request.state.request_id = request_id

        content_length = request.headers.get("content-length")
        if content_length and content_length.isdigit() and int(content_length) > self.max_body_bytes:
            logger.warning("request_body_too_large", route=request.url.path, size=int(content_length))
            return Response(
                status_code=413,
                content=b'{"error":{"code":"payload_too_large","message":"Request body exceeds the allowed size"}}',
                media_type="application/json",
                headers={"X-Request-ID": request_id},
            )

        start = time.perf_counter()
        REQUESTS_IN_PROGRESS.inc()
        try:
            response = await call_next(request)
        except Exception:
            duration_ms = (time.perf_counter() - start) * 1000
            logger.exception(
                "request_failed",
                method=request.method,
                route=request.url.path,
                duration_ms=round(duration_ms, 2),
            )
            record_request(request.method, request.url.path, 500, duration_ms)
            raise
        finally:
            REQUESTS_IN_PROGRESS.dec()

        duration_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Request-ID"] = request_id
        for header, value in _SECURITY_HEADERS.items():
            response.headers.setdefault(header, value)

        # /metrics and /health are scraped frequently; keep logs for real traffic.
        if request.url.path not in ("/metrics", "/health", "/ready"):
            logger.info(
                "request_completed",
                method=request.method,
                route=request.url.path,
                status=response.status_code,
                duration_ms=round(duration_ms, 2),
                client=request.client.host if request.client else None,
            )
        record_request(request.method, request.url.path, response.status_code, duration_ms)
        return response


class ExceptionHandlingMiddleware(BaseHTTPMiddleware):
    """Converts unhandled exceptions into a safe JSON 500 envelope (never leaks
    stack traces) and lets domain AppErrors bubble to dedicated handlers."""

    def __init__(self, app: ASGIApp, *, debug: bool = False) -> None:
        super().__init__(app)
        self.debug = debug

    async def dispatch(self, request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        try:
            return await call_next(request)
        except Exception:
            logger.exception("unhandled_exception", route=request.url.path)
            return Response(
                status_code=500,
                content=b'{"error":{"code":"internal_error","message":"An unexpected error occurred"}}',
                media_type="application/json",
            )
