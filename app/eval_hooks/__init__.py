"""EvalForge evaluation hooks for RAG Document Intelligence API.

This package provides non-intrusive, flag-gated extensions for:
- Returning detailed debug data (retrieved chunks, scores, stage timings)
- Per-request model, prompt, embedding, and chunking overrides with strict allowlists
- Namespaced Chroma collection reindexing for parameter sweeps
- W3C traceparent propagation and x-langfuse-trace-id header exposure
"""

from __future__ import annotations

import os
from typing import Any

from pydantic import BaseModel


def is_eval_hooks_enabled() -> bool:
    """Check if evaluation hooks are enabled via environment variable."""
    return os.getenv("EVAL_HOOKS_ENABLED", "false").lower() in ("true", "1", "yes")


# Allowlist for per-request model and configuration overrides
ALLOWED_LLM_MODELS = {
    "gpt-4o-mini",
    "gpt-4o",
    "gpt-4.1-mini",
    "offline",
    "fake",
    "llama-3.1-70b-versatile",
    "llama-3.3-70b-versatile",
}

ALLOWED_EMBEDDING_MODELS = {
    "text-embedding-3-small",
    "text-embedding-3-large",
    "deterministic",
    "BAAI/bge-small-en-v1.5",
    "bge-small-en-v1.5",
}

ALLOWED_CHUNK_STRATEGIES = {"fixed", "recursive", "layout"}


class ReindexRequest(BaseModel):
    """Request schema for namespaced reindexing."""
    config_hash: str
    embedding_model: str | None = None
    chunk_strategy: str | None = None
    chunk_size: int = 800
    chunk_overlap: int = 120
    document_ids: list[str] | None = None


class ReindexResponse(BaseModel):
    """Response schema for namespaced reindexing."""
    status: str
    config_hash: str
    collection_name: str
    documents_indexed: int
    chunks_indexed: int
