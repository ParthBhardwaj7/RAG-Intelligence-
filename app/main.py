"""Application entrypoint.

Run: uvicorn app.main:app --host 0.0.0.0 --port 8000
Worker process: python -m app.workers.run_worker
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1.router import api_router
from app.core.config import get_settings
from app.core.exceptions import AppError
from app.core.logging import configure_logging
from app.core.middleware import ExceptionHandlingMiddleware, RequestContextMiddleware

logger = structlog.stdlib.get_logger("main")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(level=settings.app.log_level, json_output=settings.app.log_json)

    from app.api.deps import build_container

    container = build_container(settings)
    app.state.container = container
    logger.info(
        "startup_complete",
        environment=settings.app.environment,
        storage_backend=settings.storage.backend,
        chroma_mode=settings.chroma.mode,
        retrieval_strategy=settings.retrieval.strategy,
        langfuse_enabled=bool(container.tracer.enabled),
    )
    try:
        yield
    finally:
        await container.close()
        logger.info("shutdown_complete")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="RAG Document Intelligence API",
        version="1.0.0",
        description=(
            "Production-grade Retrieval-Augmented Generation platform: upload PDFs, "
            "async ingestion, hybrid retrieval, reranking, grounded answers with citations."
        ),
        lifespan=lifespan,
        default_response_class=JSONResponse,
        docs_url="/docs" if settings.app.environment != "production" else None,
        redoc_url="/redoc" if settings.app.environment != "production" else None,
        openapi_url="/openapi.json" if settings.app.environment != "production" else None,
        servers=[{"url": settings.app.public_url}] if settings.app.public_url else None,
    )

    # Middleware (order matters: last added runs first).
    app.add_middleware(ExceptionHandlingMiddleware, debug=settings.app.debug)
    app.add_middleware(
        RequestContextMiddleware,
        max_body_bytes=settings.app.max_request_body_bytes,
    )
    if settings.app.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.app.cors_origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
            expose_headers=["X-Request-ID", "X-RateLimit-Remaining"],
            max_age=600,
        )

    # Domain error -> JSON envelope with stable codes.
    @app.exception_handler(AppError)
    async def app_error_handler(_: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_public_dict())

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "Request validation failed",
                    "details": {"errors": exc.errors()},
                }
            },
        )

    app.include_router(api_router)
    from app.api.v1.health import router as health_router

    app.include_router(health_router)  # /health, /ready, /metrics at root
    _mount_studio(app)
    return app


def _mount_studio(app: FastAPI) -> None:
    """Serve the built studio from the API origin when web/dist exists."""
    from pathlib import Path

    from fastapi import HTTPException
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    dist = Path(__file__).resolve().parents[1] / "web" / "dist"
    if not dist.is_dir():
        return
    assets = dist / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=assets), name="studio-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def studio_spa(full_path: str) -> FileResponse:
        if full_path.startswith("api/") or full_path in {"health", "ready", "metrics", "docs", "redoc", "openapi.json"}:
            raise HTTPException(status_code=404)
        candidate = (dist / full_path).resolve()
        if candidate.is_file() and candidate.is_relative_to(dist.resolve()):
            return FileResponse(candidate)
        return FileResponse(dist / "index.html")


app = create_app()
