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
    checks: dict[str, bool] = {}

    # PostgreSQL
    try:
        from sqlalchemy import text

        async with container.session_factory() as session:
            await session.execute(text("SELECT 1"))
        checks["postgres"] = True
    except Exception:
        checks["postgres"] = False

    # Redis
    if container.redis is not None:
        try:
            await container.redis.ping()
            checks["redis"] = True
        except Exception:
            checks["redis"] = False
    else:
        checks["redis"] = False

    # ChromaDB
    try:
        checks["chroma"] = await container.vector_store.health_check()
    except Exception:
        checks["chroma"] = False

    # Object storage
    try:
        checks["storage"] = await container.storage.health_check()
    except Exception:
        checks["storage"] = False

    # AI providers are intentionally NOT probed here (cost + rate limits);
    # their absence is a degraded mode, not an unready service.

    status_value = "ready" if all(checks.values()) else "degraded"
    return ReadyResponse(status=status_value, checks=checks)


@router.get("/metrics", response_class=PlainTextResponse, include_in_schema=False)
async def metrics() -> Response:
    from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
