"""Dependency failures stay inside the public error envelope."""

from __future__ import annotations

import pytest

from app.core.config import RateLimitSettings
from app.core.exceptions import QueueError, VectorStoreError
from app.infrastructure.ratelimit import RateLimiter
from tests.conftest import auth_headers, make_pdf, register_and_login, upload_pdf
from tests.e2e.test_full_flow import _upload_and_wait_ready

pytestmark = pytest.mark.resilience


class _BoomRedis:
    async def incr(self, key: str) -> int:
        del key
        raise ConnectionError("redis down")


async def test_ready_reports_redis_down_and_limiter_falls_back(api_app, monkeypatch):
    client, container, _llm = api_app

    async def _ping() -> bool:
        raise ConnectionError("redis down")

    monkeypatch.setattr(container.redis, "ping", _ping)
    ready = await client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["status"] == "degraded"
    assert ready.json()["checks"]["redis"] is False
    assert "Traceback" not in ready.text

    limiter = RateLimiter(_BoomRedis(), RateLimitSettings(enabled=True, burst_multiplier=1))  # type: ignore[arg-type]
    allowed, _remaining, _retry = await limiter.check(key="user-a", limit_per_minute=1)
    assert allowed is True
    allowed, _remaining, _retry = await limiter.check(key="user-a", limit_per_minute=1)
    assert allowed is False


async def test_chroma_outage_is_a_controlled_error_and_keeps_the_document(api_app, tmp_path, monkeypatch):
    client, container, _llm = api_app
    _, token = await register_and_login(client)
    pdf = make_pdf(["Chroma outage revenue note."], tmp_path / "chroma.pdf").read_bytes()
    doc_id = await _upload_and_wait_ready(client, container, token, pdf, filename="chroma.pdf")

    async def _search(*args, **kwargs):
        del args, kwargs
        raise VectorStoreError("down", safe_detail="Vector search is temporarily unavailable")

    monkeypatch.setattr(container.vector_store, "similarity_search", _search)
    asked = await client.post(
        "/api/v1/query",
        headers=auth_headers(token),
        json={"query": "What is the revenue note?", "document_ids": [doc_id], "strategy": "dense"},
    )
    assert asked.status_code == 502, asked.text
    assert asked.json()["error"]["code"] == "vector_store_error"
    assert "Traceback" not in asked.text
    status = await client.get(f"/api/v1/documents/{doc_id}/status", headers=auth_headers(token))
    assert status.json()["status"] == "READY"


async def test_abandoned_job_is_reclaimed_to_a_terminal_state(api_app, tmp_path):
    client, container, _llm = api_app
    _, token = await register_and_login(client)
    pdf = make_pdf(["Reclaim this revenue sentence."], tmp_path / "reclaim.pdf").read_bytes()
    upload = await upload_pdf(client, token, pdf, filename="reclaim.pdf")
    await container.queue.ensure_group()
    stolen = await container.queue.claim("crashed-worker", count=4, block_ms=500)
    assert stolen, "the upload must leave a pending queue message"
    reclaimed = await container.queue.reclaim_stale(container.worker._consumer, idle_ms=0)
    assert reclaimed
    await container.worker._handle(reclaimed[0], reclaimed=True)
    status = await client.get(f"/api/v1/documents/{upload['document_id']}/status", headers=auth_headers(token))
    assert status.json()["status"] in ("READY", "FAILED")
    assert status.json()["status"] != "PROCESSING"


async def test_queue_failure_on_upload_returns_503_without_a_ready_row(api_app, tmp_path, monkeypatch):
    client, container, _llm = api_app
    _, token = await register_and_login(client)

    async def _enqueue(data: dict) -> str:
        del data
        raise QueueError("down", safe_detail="Queue unavailable")

    monkeypatch.setattr(container.queue, "enqueue", _enqueue)
    pdf = make_pdf(["never queued"], tmp_path / "queued.pdf").read_bytes()
    response = await client.post(
        "/api/v1/documents",
        headers=auth_headers(token),
        files={"file": ("queued.pdf", pdf, "application/pdf")},
    )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "queue_unavailable"
    listed = await client.get("/api/v1/documents", headers=auth_headers(token))
    assert listed.json()["items"] == []


async def test_llm_failure_is_a_public_500_and_cache_errors_miss(api_app, tmp_path, monkeypatch):
    client, container, fake_llm = api_app
    _, token = await register_and_login(client)
    pdf = make_pdf(["Cache miss revenue 4.2 billion."], tmp_path / "cache.pdf").read_bytes()
    doc_id = await _upload_and_wait_ready(client, container, token, pdf, filename="cache.pdf")

    async def _broken_get(key: str):
        del key
        raise ConnectionError("cache down")

    monkeypatch.setattr(container.query_cache.redis, "get", _broken_get)
    fake_llm.responder = "Revenue was 4.2 billion [1]."
    asked = await client.post(
        "/api/v1/query",
        headers=auth_headers(token),
        json={"query": "What revenue is cached?", "document_ids": [doc_id]},
    )
    assert asked.status_code == 200, asked.text
    assert asked.json()["metadata"]["cache_hit"] is False

    async def _explode(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("llm exploded")

    monkeypatch.setattr(fake_llm, "generate", _explode)
    failed = await client.post(
        "/api/v1/query",
        headers=auth_headers(token),
        json={"query": "this attempt should not leak", "document_ids": [doc_id]},
    )
    assert failed.status_code == 500
    assert failed.json()["error"]["code"] == "internal_error"
    assert "Traceback" not in failed.text
    assert "llm exploded" not in failed.text
    activity = await client.get("/api/v1/activity/queries", headers=auth_headers(token))
    questions = [item["query"] for item in activity.json()["items"]]
    assert "this attempt should not leak" not in questions
