"""Tests for EvalForge evaluation hooks in RAG Intelligence."""

import os
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from app.eval_hooks import (
    ALLOWED_CHUNK_STRATEGIES,
    ALLOWED_EMBEDDING_MODELS,
    ALLOWED_LLM_MODELS,
    is_eval_hooks_enabled,
)
from app.main import create_app


@pytest.fixture
def client():
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


def test_eval_hooks_flag_detection(monkeypatch):
    monkeypatch.delenv("EVAL_HOOKS_ENABLED", raising=False)
    assert not is_eval_hooks_enabled()

    monkeypatch.setenv("EVAL_HOOKS_ENABLED", "true")
    assert is_eval_hooks_enabled()

    monkeypatch.setenv("EVAL_HOOKS_ENABLED", "0")
    assert not is_eval_hooks_enabled()


def test_allowlists_are_strict():
    assert "gpt-4o-mini" in ALLOWED_LLM_MODELS
    assert "text-embedding-3-small" in ALLOWED_EMBEDDING_MODELS
    assert "recursive" in ALLOWED_CHUNK_STRATEGIES
    assert "malicious-model" not in ALLOWED_LLM_MODELS


def test_reindex_forbidden_when_flag_off(client, monkeypatch):
    monkeypatch.setenv("EVAL_HOOKS_ENABLED", "false")
    resp = client.post(
        "/api/v1/admin/reindex",
        json={"config_hash": "test_hash_123"},
        headers={"X-Admin-Token": os.environ["AUTH_ADMIN_TOKEN"]},
    )
    assert resp.status_code in (401, 403)


def test_disallowed_model_rejected(client, monkeypatch):
    monkeypatch.setenv("EVAL_HOOKS_ENABLED", "true")
    from app.api.dependencies import get_current_user

    app = client.app
    mock_user = MagicMock(id=uuid.UUID("00000000-0000-0000-0000-000000000001"), is_superuser=False)
    app.dependency_overrides[get_current_user] = lambda: mock_user
    try:
        resp = client.post(
            "/api/v1/query",
            json={"query": "test query", "llm_model": "unapproved-model-xxx"},
        )
        assert resp.status_code == 400
        assert "Disallowed llm_model" in resp.json()["detail"]
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def test_flag_off_ignores_overrides_and_debug(client, monkeypatch):
    monkeypatch.setenv("EVAL_HOOKS_ENABLED", "false")
    from app.api.dependencies import get_container, get_current_user

    app = client.app
    mock_user = MagicMock(id=uuid.UUID("00000000-0000-0000-0000-000000000001"), is_superuser=False)
    app.dependency_overrides[get_current_user] = lambda: mock_user

    mock_container = MagicMock()
    mock_service = AsyncMock()
    mock_pipe_res = MagicMock(
        answer="Normal answer",
        sources=[],
        metadata={
            "latency_ms": 10.0,
            "retrieval_count": 0,
            "reranked_count": 0,
            "model": "gpt-4o-mini",
            "trace_id": "tr_123",
        },
    )
    mock_service.ask.return_value = mock_pipe_res
    mock_container.query_service = mock_service
    app.dependency_overrides[get_container] = lambda: mock_container

    try:
        resp = client.post(
            "/api/v1/query",
            json={"query": "test query", "include_debug": True, "llm_model": "unapproved-model-xxx"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["answer"] == "Normal answer"
        assert data.get("debug") is None
        assert "x-langfuse-trace-id" not in resp.headers
    finally:
        app.dependency_overrides.pop(get_current_user, None)
        app.dependency_overrides.pop(get_container, None)


def test_flag_on_returns_debug_and_header(client, monkeypatch):
    monkeypatch.setenv("EVAL_HOOKS_ENABLED", "true")
    from app.api.dependencies import get_container, get_current_user

    app = client.app
    mock_user = MagicMock(id=uuid.UUID("00000000-0000-0000-0000-000000000001"), is_superuser=False)
    app.dependency_overrides[get_current_user] = lambda: mock_user

    mock_container = MagicMock()
    mock_service = AsyncMock()
    mock_pipe_res = MagicMock(
        answer="Eval answer",
        sources=[],
        metadata={
            "latency_ms": 10.0,
            "retrieval_count": 2,
            "reranked_count": 1,
            "model": "gpt-4o-mini",
            "trace_id": "tr_12345",
        },
        debug={"retrieved_chunks": [{"id": "c1"}], "stage_timings_ms": {"retrieval_ms": 5.0}},
    )
    mock_service.ask.return_value = mock_pipe_res
    mock_container.query_service = mock_service
    app.dependency_overrides[get_container] = lambda: mock_container

    try:
        resp = client.post(
            "/api/v1/query",
            json={"query": "test query", "include_debug": True, "llm_model": "gpt-4o-mini"},
            headers={"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["answer"] == "Eval answer"
        assert data.get("debug") is not None
        assert resp.headers.get("x-langfuse-trace-id") == "tr_12345"
        assert resp.headers.get("x-trace-id") == "tr_12345"
    finally:
        app.dependency_overrides.pop(get_current_user, None)
        app.dependency_overrides.pop(get_container, None)


def test_chunk_view_byte_identical_when_flag_off():
    """Verify _chunk_view preserves exact legacy structure and 400-char truncation when flag is off."""
    from app.domain.query.pipeline import _chunk_view
    from app.domain.retrieval.base import RetrievedChunk

    long_text = "A" * 800
    chunk = RetrievedChunk(
        chunk_id="chunk-123",
        document_id="doc-456",
        content=long_text,
        score=0.9876543,
        page_number=3,
        chunk_index=2,
        metadata={"filename": "report.pdf", "fused_score": 0.85},
    )

    # Flag off / default behavior: full_snippet=False
    legacy_view = _chunk_view(chunk, full_snippet=False)
    expected_legacy = {
        "chunk_id": "chunk-123",
        "document_id": "doc-456",
        "page": 3,
        "chunk_index": 2,
        "score": 0.987654,
        "snippet": "A" * 400,
        "fused_score": 0.85,
    }
    assert legacy_view == expected_legacy
    assert len(legacy_view["snippet"]) == 400
    assert "content" not in legacy_view
    assert "filename" not in legacy_view

    # Flag on: full_snippet=True
    eval_view = _chunk_view(chunk, full_snippet=True)
    assert len(eval_view["snippet"]) == 800
    assert eval_view["content"] == long_text
    assert eval_view["filename"] == "report.pdf"


def test_override_cannot_reach_another_tenant_collection(client, monkeypatch):
    """Verify collection_override strictly enforces ^rag_eval_[a-z0-9_]{1,64}$ and rejects tenant bypasses."""
    import uuid
    from unittest.mock import MagicMock

    from app.api.dependencies import get_current_user

    monkeypatch.setenv("EVAL_HOOKS_ENABLED", "true")
    app = client.app
    mock_user = MagicMock(id=uuid.UUID("00000000-0000-0000-0000-000000000001"), is_superuser=False)
    app.dependency_overrides[get_current_user] = lambda: mock_user

    try:
        # 1. Reject rag_docs_* (attempt to hit another tenant's production docs)
        resp = client.post(
            "/api/v1/query",
            json={"query": "test", "collection_override": "rag_docs_victim_tenant_123"},
            headers={"X-Eval-Mode": "true"},
        )
        assert resp.status_code == 422, f"Expected 422 validation error, got {resp.status_code}"

        # 2. Reject raw tenant IDs
        resp2 = client.post(
            "/api/v1/query",
            json={"query": "test", "collection_override": "victim_tenant_123"},
            headers={"X-Eval-Mode": "true"},
        )
        assert resp2.status_code == 422, f"Expected 422 validation error, got {resp2.status_code}"

        # 3. Accept strictly rag_eval_* format
        from app.schemas.query import QueryRequest

        valid_req = QueryRequest(query="test", collection_override="rag_eval_sweep_trial_01")
        assert valid_req.collection_override == "rag_eval_sweep_trial_01"
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def test_rate_limit_still_applies_without_admin_token(client, monkeypatch):
    """Verify that a non-admin sending X-Eval-Mode is NOT allowed to bypass rate limits."""
    import uuid
    from unittest.mock import AsyncMock, MagicMock

    from app.api.dependencies import get_container, get_current_user
    from app.domain.query.pipeline import PipelineResponse
    from app.schemas.query import QueryMetadataModel

    monkeypatch.setenv("EVAL_HOOKS_ENABLED", "true")
    app = client.app
    normal_user = MagicMock(id=uuid.UUID("00000000-0000-0000-0000-000000000002"), is_superuser=False)
    app.dependency_overrides[get_current_user] = lambda: normal_user

    mock_service = AsyncMock()
    mock_service.ask.return_value = PipelineResponse(
        answer="Normal answer",
        sources=[],
        metadata=QueryMetadataModel(latency_ms=10.0, retrieval_count=0, reranked_count=0, model="mock"),
    )
    mock_container = MagicMock()
    mock_container.query_service = mock_service
    app.dependency_overrides[get_container] = lambda: mock_container

    import app.api.v1.query as query_module

    enforce_called = []

    async def mock_enforce(request, user):
        enforce_called.append((request, user))

    monkeypatch.setattr(query_module, "enforce_rate_limit", mock_enforce)

    try:
        # Case A: Non-admin with X-Eval-Mode: true -> enforce_rate_limit MUST be called!
        resp = client.post(
            "/api/v1/query",
            json={"query": "rate limited test"},
            headers={"X-Eval-Mode": "true"},
        )
        assert resp.status_code == 200
        assert len(enforce_called) == 1, "Rate limit should have been enforced for non-admin"

        # Case B: Admin with X-Eval-Mode: true and X-Admin-Token -> enforce_rate_limit is bypassed!
        enforce_called.clear()
        resp2 = client.post(
            "/api/v1/query",
            json={"query": "admin eval test"},
            headers={"X-Eval-Mode": "true", "X-Admin-Token": os.environ["AUTH_ADMIN_TOKEN"]},
        )
        assert resp2.status_code == 200
        assert len(enforce_called) == 0, "Rate limit should have been bypassed for admin"
    finally:
        app.dependency_overrides.pop(get_current_user, None)
        app.dependency_overrides.pop(get_container, None)


def test_cache_still_works_for_normal_requests_with_flag_on(monkeypatch):
    """Verify that when EVAL_HOOKS_ENABLED=true, normal production requests continue to use cache."""
    import asyncio
    from unittest.mock import AsyncMock

    from app.core.config import RetrievalSettings
    from app.domain.query.pipeline import PipelineRequest, RAGPipeline

    monkeypatch.setenv("EVAL_HOOKS_ENABLED", "true")

    mock_cache = AsyncMock()
    mock_cache.build_key.return_value = "cached_key_123"
    mock_cache.get.return_value = {
        "answer": "Cached response",
        "sources": [],
        "metadata": {
            "model": "gpt-4o-mini",
            "latency_ms": 5.0,
            "retrieval_count": 0,
            "reranked_count": 0,
            "cache_hit": True,
        },
    }

    mock_retriever = AsyncMock()
    mock_reranker = AsyncMock()
    mock_llm = AsyncMock()
    mock_llm.model_name = "gpt-4o-mini"

    settings = RetrievalSettings()
    pipeline = RAGPipeline(
        retriever=mock_retriever,
        reranker=mock_reranker,
        llm=mock_llm,
        cache=mock_cache,
        retrieval_settings=settings,
        retrievers={"dense": mock_retriever},
    )

    # 1. Normal request (no eval overrides) -> MUST check cache
    normal_req = PipelineRequest(
        query="Hello cached world",
        namespace="user-1",
        user_id="user-1",
        document_hashes=["hash1"],
    )

    res = asyncio.run(pipeline.run(normal_req))
    assert res.cache_hit is True
    assert res.answer == "Cached response"
    assert mock_cache.get.called, "Cache.get should be called for normal request"

    # 2. Eval request (with collection_override) -> MUST bypass cache
    mock_cache.get.reset_mock()
    mock_retriever.retrieve.return_value = []
    mock_retriever.collect.return_value = ([], {})
    eval_req = PipelineRequest(
        query="Hello eval world",
        namespace="user-1",
        user_id="user-1",
        document_hashes=["hash1"],
        collection_override="rag_eval_sweep_01",
        llm_model="offline",
    )
    asyncio.run(pipeline.run(eval_req))
    assert mock_cache.get.called is False, "Cache.get should be bypassed for eval request"
