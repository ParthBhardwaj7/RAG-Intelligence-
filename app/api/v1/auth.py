"""Auth routes: register + login."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, status

from app.api.dependencies import enforce_rate_limit, get_container
from app.api.deps import ServiceContainer
from app.application.auth_service import AuthService
from app.schemas.auth import LoginRequest, RegisterRequest, TokenResponse, UserResponse

router = APIRouter(prefix="/auth", tags=["auth"])


def _auth_service(container: ServiceContainer) -> AuthService:
    return container.auth_service  # type: ignore[return-value]


@router.post("/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED, summary="Create an account")
async def register(
    payload: RegisterRequest,
    request: Request,
    container: ServiceContainer = Depends(get_container),
) -> UserResponse:
    await enforce_rate_limit(request)
    user = await _auth_service(container).register(payload.email, payload.password)
    return UserResponse.from_model(user)


@router.post("/login", response_model=TokenResponse, summary="Obtain a bearer token")
async def login(
    payload: LoginRequest,
    request: Request,
    container: ServiceContainer = Depends(get_container),
) -> TokenResponse:
    await enforce_rate_limit(request)
    tokens = await _auth_service(container).login(payload.email, payload.password)
    return TokenResponse(**tokens)
