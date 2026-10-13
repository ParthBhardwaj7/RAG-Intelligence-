"""FastAPI dependencies: container access, DB session, auth, rate limiting."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator

import structlog
from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import ServiceContainer
from app.core.config import get_settings
from app.core.exceptions import AuthenticationError, RateLimitExceededError
from app.core.security import decode_access_token
from app.infrastructure.database.models import User

logger = structlog.stdlib.get_logger("api.deps")

_bearer_scheme = HTTPBearer(auto_error=False)


async def get_container(request: Request) -> ServiceContainer:
    container: ServiceContainer | None = getattr(request.app.state, "container", None)
    if container is None:
        raise RuntimeError("Service container is not initialised")
    return container


async def get_db_session(
    container: ServiceContainer = Depends(get_container),
) -> AsyncIterator[AsyncSession]:
    async with container.session_factory() as session:
        yield session


async def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    container: ServiceContainer = Depends(get_container),
) -> User:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise AuthenticationError("Not authenticated", safe_detail="Missing bearer token.")
    settings = get_settings().auth
    payload = decode_access_token(credentials.credentials, settings)
    subject = payload.get("sub", "")
    raw = subject.removeprefix("user_")
    try:
        user_id = uuid.UUID(hex=raw)
    except ValueError as exc:
        raise AuthenticationError("Invalid token subject") from exc

    from app.infrastructure.database.repositories.user_repository import UserRepository

    async with container.session_factory() as session:
        user = await UserRepository(session).get(user_id)
    if user is None or not user.is_active:
        raise AuthenticationError("Unknown or inactive user")
    request.state.user_id = f"user_{user.id.hex}"
    return user


async def enforce_rate_limit(
    request: Request,
    user: User | None = None,
) -> None:
    """Per-route rate limiting. Applied explicitly in routes that need it and
    globally (IP-based) via middleware registration order in main.py."""
    container: ServiceContainer = request.app.state.container
    identity = (
        f"user_{user.id.hex}" if user is not None else (f"ip_{request.client.host if request.client else 'unknown'}")
    )
    limits = container.settings.rate_limit
    limit = limits.requests_per_minute
    if request.url.path.endswith("/query"):
        limit = limits.query_requests_per_minute
    elif request.method == "POST" and "/documents" in request.url.path:
        limit = limits.upload_requests_per_minute
    allowed, remaining, retry_after = await container.rate_limiter.check(key=identity, limit_per_minute=limit)
    request.state.rate_limit_remaining = remaining
    if not allowed:
        raise RateLimitExceededError(
            "Rate limit exceeded",
            safe_detail="Too many requests. Please slow down.",
            details={"retry_after_seconds": retry_after},
        )
