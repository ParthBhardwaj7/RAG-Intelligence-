"""Tests for EvalForge evaluation hooks in RAG Intelligence."""

import uuid
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from fastapi.testclient import TestClient

from app.eval_hooks import (
    ALLOWED_CHUNK_STRATEGIES,
    ALLOWED_EMBEDDING_MODELS,
    ALLOWED_LLM_MODELS,
    is_eval_hooks_enabled,
)
from app.main import create_app
from app.schemas.query import QueryRequest, QueryResponse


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
        headers={"X-Admin-Token": "super-admin-secret-token"},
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
    from app.api.dependencies import get_current_user, get_container
    app = client.app
    mock_user = MagicMock(id=uuid.UUID("00000000-0000-0000-0000-000000000001"), is_superuser=False)
    app.dependency_overrides[get_current_user] = lambda: mock_user

    mock_container = MagicMock()
    mock_service = AsyncMock()
    mock_pipe_res = MagicMock(
        answer="Normal answer",
        sources=[],
        metadata={"latency_ms": 10.0, "retrieval_count": 0, "reranked_count": 0, "model": "gpt-4o-mini", "trace_id": "tr_123"},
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
    from app.api.dependencies import get_current_user, get_container
    app = client.app
    mock_user = MagicMock(id=uuid.UUID("00000000-0000-0000-0000-000000000001"), is_superuser=False)
    app.dependency_overrides[get_current_user] = lambda: mock_user

    mock_container = MagicMock()
    mock_service = AsyncMock()
    mock_pipe_res = MagicMock(
        answer="Eval answer",
        sources=[],
        metadata={"latency_ms": 10.0, "retrieval_count": 2, "reranked_count": 1, "model": "gpt-4o-mini", "trace_id": "tr_12345"},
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
