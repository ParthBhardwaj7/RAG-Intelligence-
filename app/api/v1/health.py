"""Health / readiness / metrics routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import PlainTextResponse

from app.api.dependencies import get_container
from app.api.deps import ServiceContainer
from app.schemas.common import HealthResponse, ReadyResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Liveness probe")
async def health(request: Request) -> HealthResponse:
    container: ServiceContainer = request.app.state.container
    return HealthResponse(
        status="ok",
        environment=container.settings.app.environment,
        version=container.settings.app.name and "1.0.0",
    )


@router.get("/ready", response_model=ReadyResponse, summary="Readiness probe (checks dependencies)")
async def ready(
    container: ServiceContainer = Depends(get_container),
) -> ReadyResponse:
    # AI providers are intentionally NOT probed here (cost + rate limits).
    # Worker heartbeat is informational: a quiet worker does not fail readiness.
    from app.application.studio_service import StudioService

    extra = await StudioService(container).readiness()
    return ReadyResponse(
        status=str(extra["status"]),
        checks=extra["checks"],
        worker=extra.get("worker"),
        queue_depth=extra.get("queue_depth"),
        langfuse_configured=extra.get("langfuse_configured"),
        storage_backend=extra.get("storage_backend"),
    )


@router.get("/metrics", response_class=PlainTextResponse, include_in_schema=False)
async def metrics() -> Response:
    from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
