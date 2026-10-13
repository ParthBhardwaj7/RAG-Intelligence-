"""v1 API router aggregation. Health/metrics live at app root (main.py)."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1 import auth, documents, query

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(auth.router)
api_router.include_router(documents.router)
api_router.include_router(query.router)
