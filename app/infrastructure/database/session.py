"""Async engine + session management.

The engine is created once per process. Sessions are handed out per-request via
the FastAPI dependency or per-worker-task via `session_scope`.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import DatabaseSettings, get_settings
from app.infrastructure.database.base import Base


def create_engine(db_settings: DatabaseSettings | None = None) -> AsyncEngine:
    settings = db_settings or get_settings().db
    connect_args: dict = {}
    if settings.url.startswith("sqlite"):
        # Allow pooled sqlite connections to be reused across event loops in tests.
        connect_args = {"check_same_thread": False}
    return create_async_engine(
        settings.url,
        echo=settings.echo,
        pool_pre_ping=True,
        pool_size=None if settings.url.startswith("sqlite") else settings.pool_size,
        max_overflow=None if settings.url.startswith("sqlite") else settings.max_overflow,
        pool_timeout=settings.pool_timeout_seconds,
        pool_recycle=settings.pool_recycle_seconds,
        connect_args=connect_args,
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)


async def init_models(engine: AsyncEngine) -> None:
    """Create tables from metadata (dev/test bootstrap; production uses Alembic)."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


@asynccontextmanager
async def session_scope(factory: async_sessionmaker[AsyncSession]) -> AsyncIterator[AsyncSession]:
    """Transactional scope: commit on success, rollback on error."""
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


def make_session_getter(factory: async_sessionmaker[AsyncSession]) -> Callable[[], AsyncIterator[AsyncSession]]:
    async def _get_session() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            yield session

    return _get_session
