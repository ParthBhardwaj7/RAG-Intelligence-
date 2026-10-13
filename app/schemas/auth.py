"""Auth request/response schemas."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, EmailStr, Field

if TYPE_CHECKING:
    from app.infrastructure.database.models import User


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=10, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"  # noqa: S105 (scheme name, not a secret)


class UserResponse(BaseModel):
    user_id: str
    email: EmailStr

    @classmethod
    def from_model(cls, user: User) -> UserResponse:
        return cls(user_id=f"user_{user.id.hex}", email=user.email)
