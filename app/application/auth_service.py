"""Authentication application service: registration and login."""

from __future__ import annotations

import uuid

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import AuthSettings
from app.core.exceptions import AlreadyExistsError, AuthenticationError
from app.core.security import (
    create_access_token,
    hash_password,
    validate_email_format,
    verify_password,
)
from app.infrastructure.database.models import User
from app.infrastructure.database.repositories.user_repository import UserRepository

logger = structlog.stdlib.get_logger("auth.service")


class AuthService:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession], auth_settings: AuthSettings) -> None:
        self.session_factory = session_factory
        self.settings = auth_settings

    async def register(self, email: str, password: str) -> User:
        email = email.strip().lower()
        if not validate_email_format(email):
            raise AuthenticationError("Invalid email address", safe_detail="Please provide a valid email address.")
        if len(password) < self.settings.min_password_length:
            raise AuthenticationError(
                "Password too short",
                safe_detail=f"Password must be at least {self.settings.min_password_length} characters.",
            )
        async with self.session_factory() as session:
            repo = UserRepository(session)
            if await repo.get_by_email(email) is not None:
                raise AlreadyExistsError(
                    "Email already registered", safe_detail="An account with this email already exists."
                )
            user = await repo.create(email, hash_password(password, self.settings.bcrypt_rounds))
            await session.commit()
            logger.info("user_registered", user_id=f"user_{user.id.hex}")
            return user

    async def login(self, email: str, password: str) -> dict:
        email = email.strip().lower()
        async with self.session_factory() as session:
            user = await UserRepository(session).get_by_email(email)
            # Same error for unknown email and wrong password: no account enumeration.
            if user is None or not user.is_active or not verify_password(password, user.password_hash):
                raise AuthenticationError("Invalid credentials", safe_detail="Incorrect email or password.")
            token = create_access_token(f"user_{user.id.hex}", self.settings)
            logger.info("user_login", user_id=f"user_{user.id.hex}")
            return {"access_token": token, "token_type": "bearer"}

    async def get_user(self, user_id: uuid.UUID) -> User | None:
        async with self.session_factory() as session:
            return await UserRepository(session).get(user_id)
