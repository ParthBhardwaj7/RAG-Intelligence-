"""Shared API schema primitives."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class ErrorBody(BaseModel):
    code: str
    message: str
    details: dict[str, Any] | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody


class HealthResponse(BaseModel):
    status: str
    version: str = "1.0.0"
    environment: str = "local"


class ReadyResponse(BaseModel):
    status: str
    checks: dict[str, bool]
