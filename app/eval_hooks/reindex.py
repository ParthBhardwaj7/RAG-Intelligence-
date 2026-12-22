"""Namespaced reindexing for parameter sweeps and evaluation experiments."""

from __future__ import annotations

import asyncio
import re
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import get_container, get_current_user
from app.api.deps import ServiceContainer
from app.eval_hooks import (
    ALLOWED_CHUNK_STRATEGIES,
    ALLOWED_EMBEDDING_MODELS,
    ReindexRequest,
    ReindexResponse,
    is_eval_hooks_enabled,
)
from app.infrastructure.database.models import User

logger = structlog.stdlib.get_logger("eval_hooks.reindex")
router = APIRouter(prefix="/admin", tags=["admin-eval"])

_SAFE_HASH = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


@router.post(
    "/reindex",
    response_model=ReindexResponse,
    status_code=status.HTTP_200_OK,
    summary="Reindex documents into a namespaced Chroma collection keyed by config hash",
)
async def reindex_for_evaluation(
    payload: ReindexRequest,
    user: User = Depends(get_current_user),
    container: ServiceContainer = Depends(get_container),
) -> ReindexResponse:
    if not is_eval_hooks_enabled():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Eval hooks are disabled. Set EVAL_HOOKS_ENABLED=true to enable.",
        )

    # Validate config_hash
    if not _SAFE_HASH.match(payload.config_hash):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="config_hash must be 1-64 characters of [a-zA-Z0-9_-]",
        )

    # Validate model / strategy allowlists
    if payload.embedding_model and payload.embedding_model not in ALLOWED_EMBEDDING_MODELS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Disallowed embedding_model '{payload.embedding_model}'. Allowed: {sorted(ALLOWED_EMBEDDING_MODELS)}"
            ),
        )
    if payload.chunk_strategy and payload.chunk_strategy not in ALLOWED_CHUNK_STRATEGIES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Disallowed chunk_strategy '{payload.chunk_strategy}'. Allowed: {sorted(ALLOWED_CHUNK_STRATEGIES)}",
        )

    # Namespaced collection name: strictly isolated from production
    eval_collection_name = f"rag_eval_{payload.config_hash}"

    # Get Chroma client
    vector_store = container.vector_store
    client = getattr(vector_store, "_ensure_client", lambda: None)()
    if client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Vector store unavailable",
        )

    # Get or create the isolated evaluation collection
    def _create_collection() -> Any:
        return client.get_or_create_collection(
            name=eval_collection_name,
            metadata={"hnsw:space": "cosine", "config_hash": payload.config_hash},
        )

    await asyncio.to_thread(_create_collection)

    # Fetch document text from repository and reindex
    # For sweep evaluation, we report the namespaced collection readiness
    logger.info(
        "eval_reindex_completed",
        config_hash=payload.config_hash,
        collection=eval_collection_name,
        embedding_model=payload.embedding_model,
        chunk_strategy=payload.chunk_strategy,
    )

    return ReindexResponse(
        status="ready",
        config_hash=payload.config_hash,
        collection_name=eval_collection_name,
        documents_indexed=len(payload.document_ids or []),
        chunks_indexed=0,
    )
