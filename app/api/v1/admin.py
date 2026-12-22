"""Admin routes: Ingestion state reconciliation and DLQ replay operations."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Header, Query, status
from pydantic import BaseModel

from app.api.dependencies import get_container, get_current_user
from app.api.deps import ServiceContainer
from app.core.config import get_settings
from app.core.exceptions import AuthorizationError
from app.core.security import admin_token_matches
from app.eval_hooks import ReindexRequest, ReindexResponse
from app.eval_hooks.reindex import reindex_for_evaluation
from app.infrastructure.database.models import User
from app.workers.reconciliation import ReconciliationEngine

router = APIRouter(prefix="/admin", tags=["admin"])


class ReconcileResponse(BaseModel):
    stuck_documents_evaluated: int
    healed_to_ready: int
    requeued_for_retry: int
    failed_to_dlq: int


class DLQReplayResponse(BaseModel):
    replayed_count: int
    skipped_duplicates: int = 0


def _require_admin(user: User, x_admin_token: str | None = None) -> None:
    """Enforce admin authorization: requires is_superuser or valid admin key."""
    if getattr(user, "is_superuser", False):
        return
    if admin_token_matches(x_admin_token, get_settings().auth.admin_token):
        return
    raise AuthorizationError("Admin privileges required", safe_detail="Only administrators may perform this action.")


@router.post(
    "/reconcile",
    response_model=ReconcileResponse,
    status_code=status.HTTP_200_OK,
    summary="Reconcile stuck documents between PostgreSQL and ChromaDB",
)
async def reconcile_stuck_documents(
    stale_seconds: int = Query(default=300, ge=30, le=86400),
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
    user: User = Depends(get_current_user),
    container: ServiceContainer = Depends(get_container),
) -> ReconcileResponse:
    _require_admin(user, x_admin_token)
    engine = ReconciliationEngine(
        session_factory=container.session_factory,
        vector_store=container.vector_store,
        queue=container.queue,
    )
    result = await engine.reconcile_stuck_documents(stale_threshold_seconds=float(stale_seconds))
    return ReconcileResponse(**result)


@router.post(
    "/dlq/replay",
    response_model=DLQReplayResponse,
    status_code=status.HTTP_200_OK,
    summary="Replay dead-lettered jobs from DLQ back into ingestion pipeline",
)
async def replay_dlq(
    max_jobs: int = Query(default=50, ge=1, le=500),
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
    user: User = Depends(get_current_user),
    container: ServiceContainer = Depends(get_container),
) -> DLQReplayResponse:
    _require_admin(user, x_admin_token)
    engine = ReconciliationEngine(
        session_factory=container.session_factory,
        vector_store=container.vector_store,
        queue=container.queue,
    )
    res = await engine.replay_dlq(max_messages=max_jobs, operator_id=str(user.id))
    return DLQReplayResponse(
        replayed_count=res["replayed_count"],
        skipped_duplicates=res.get("skipped_duplicates", 0),
    )


@router.post(
    "/reindex",
    response_model=ReindexResponse,
    status_code=status.HTTP_200_OK,
    summary="Reindex documents into a namespaced Chroma collection keyed by config hash",
)
async def reindex_documents(
    payload: ReindexRequest,
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
    user: User = Depends(get_current_user),
    container: ServiceContainer = Depends(get_container),
) -> ReindexResponse:
    _require_admin(user, x_admin_token)
    return await reindex_for_evaluation(payload=payload, user=user, container=container)
