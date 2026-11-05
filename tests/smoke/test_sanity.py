"""Short gate for the production path: health, auth, one document, one answer."""

from __future__ import annotations

import pytest

from tests.conftest import auth_headers, make_pdf, register_and_login
from tests.e2e.test_full_flow import _upload_and_wait_ready

pytestmark = pytest.mark.smoke


async def test_health_ready_and_metrics(api_app):
    client, _container, _llm = api_app
    health = await client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    ready = await client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"
    assert ready.json()["checks"]["postgres"] is True
    assert ready.json()["checks"]["redis"] is True

    metrics = await client.get("/metrics")
    assert metrics.status_code == 200
    assert "text/plain" in metrics.headers["content-type"]
    assert b"# HELP" in metrics.content or "rag_" in metrics.text


async def test_register_login_and_empty_library(api_app):
    client, _container, _llm = api_app
    missing = await client.get("/api/v1/documents")
    assert missing.status_code == 401
    assert missing.json()["error"]["code"]

    _email, token = await register_and_login(client)
    listed = await client.get("/api/v1/documents", headers=auth_headers(token))
    assert listed.status_code == 200
    body = listed.json()
    assert body["items"] == []
    assert body["total"] == 0


async def test_upload_query_and_summary(api_app, tmp_path):
    client, container, fake_llm = api_app
    _email, token = await register_and_login(client)
    pdf = make_pdf(["Smoke test revenue was 4.2 billion dollars in 2025."], tmp_path / "smoke.pdf")
    doc_id = await _upload_and_wait_ready(client, container, token, pdf.read_bytes(), filename="smoke.pdf")

    fake_llm.responder = "Revenue was 4.2 billion dollars [1]."
    asked = await client.post(
        "/api/v1/query",
        headers=auth_headers(token),
        json={"query": "What was revenue?", "document_ids": [doc_id]},
    )
    assert asked.status_code == 200, asked.text
    payload = asked.json()
    assert payload["answer"]
    assert "sources" in payload
    assert payload["metadata"]["model"]

    summary = await client.get("/api/v1/studio/summary", headers=auth_headers(token))
    assert summary.status_code == 200
    assert summary.json()["documents"]["ready"] >= 1
    assert summary.json()["documents"]["total"] >= 1


async def test_openapi_lists_the_product_surface(api_app):
    client, _container, _llm = api_app
    spec = await client.get("/openapi.json")
    assert spec.status_code == 200
    paths = spec.json()["paths"]
    for path in (
        "/api/v1/auth/register",
        "/api/v1/auth/login",
        "/api/v1/documents",
        "/api/v1/query",
        "/api/v1/studio/summary",
        "/health",
        "/ready",
    ):
        assert path in paths
