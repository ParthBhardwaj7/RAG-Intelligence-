"""E2E tests: register -> login -> upload -> async ingest -> READY -> query ->
answer + citations -> delete. Exercises the real stack (Postgres, Redis,
ChromaDB, worker, queue) with the deterministic offline providers."""

from __future__ import annotations

import pytest

from tests.conftest import (
    auth_headers,
    drain_worker,
    make_pdf,
    register_and_login,
    upload_pdf,
)

pytestmark = pytest.mark.e2e


@pytest.fixture()
def report_pdf_bytes(tmp_path):
    path = make_pdf(
        [
            "Aurora Dynamics financial summary. In fiscal year 2025 the company "
            "reported total revenue of 4.2 billion dollars, up 12 percent from 2024. "
            "Gross margin improved to 61 percent.",
            "Operating expenses grew to 1.9 billion dollars driven by research and "
            "development investment. Net income reached 540 million dollars.",
            "The Aurora Cloud platform added 120 enterprise customers in 2025, "
            "bringing the total to 900 active enterprise accounts worldwide.",
        ],
        tmp_path / "aurora.pdf",
        title="Aurora Dynamics 2025 Annual Report",
    )
    return path.read_bytes()


async def _upload_and_wait_ready(
    client, container, token: str, pdf_bytes: bytes, max_ticks: int = 40, filename: str = "test.pdf"
) -> str:
    upload = await upload_pdf(client, token, pdf_bytes, filename=filename)
    doc_id = upload["document_id"]
    for _ in range(max_ticks):
        await drain_worker(container)
        r = await client.get(f"/api/v1/documents/{doc_id}/status", headers=auth_headers(token))
        if r.json()["status"] == "READY":
            return doc_id
        if r.json()["status"] == "FAILED":
            raise AssertionError(f"ingestion failed: {r.json()}")
    raise AssertionError("document did not become READY in time")


CORRUPT_PDF = b"%PDF-1.7 not actually a pdf"


async def _corrupt_stored_blob(container, document_id: str, payload: bytes = CORRUPT_PDF) -> None:
    """Overwrite an uploaded document's stored bytes before the worker runs.

    Upload-time scanning rejects unreadable PDFs with 415, so a corrupt file can
    only reach the worker if the stored object goes bad after upload (partial
    write, bit rot, manual edit). This simulates exactly that.
    """
    import uuid

    from sqlalchemy import select

    from app.infrastructure.database.models import Document

    doc_uuid = uuid.UUID(hex=document_id.removeprefix("doc_"))
    async with container.session_factory() as session:
        result = await session.execute(select(Document.storage_key).where(Document.id == doc_uuid))
        storage_key = result.scalar_one()
    await container.storage.upload(storage_key, payload)


class TestFullDocumentLifecycle:
    async def test_upload_ingest_query_cite_delete(self, api_app, report_pdf_bytes):
        client, container, fake_llm = api_app

        _email, token = await register_and_login(client)
        doc_id = await _upload_and_wait_ready(client, container, token, report_pdf_bytes, filename="aurora.pdf")

        # Document metadata reflects ingestion.
        r = await client.get(f"/api/v1/documents/{doc_id}", headers=auth_headers(token))
        body = r.json()
        assert body["status"] == "READY"
        assert body["page_count"] == 3
        assert body["chunk_count"] > 0
        assert body["filename"] == "aurora.pdf"

        # Query the document.
        fake_llm.responder = "Aurora Dynamics reported total revenue of 4.2 billion dollars in fiscal year 2025 [1]."
        r = await client.post(
            "/api/v1/query",
            headers=auth_headers(token),
            json={"query": "What was Aurora Dynamics' revenue in 2025?", "document_ids": [doc_id], "top_k": 5},
        )
        assert r.status_code == 200, r.text
        payload = r.json()
        assert "4.2 billion" in payload["answer"]
        assert payload["sources"], "citations must be present"
        source = payload["sources"][0]
        assert source["document_id"] == doc_id
        assert source["page"] in (1, 2, 3)
        assert source["chunk_id"]
        assert source["filename"] == "aurora.pdf"
        meta = payload["metadata"]
        assert meta["model"] == "fake-llm"
        assert meta["latency_ms"] > 0
        assert meta["retrieval_count"] > 0
        assert meta["input_tokens"] > 0

        # Cache hit on identical repeat query.
        r2 = await client.post(
            "/api/v1/query",
            headers=auth_headers(token),
            json={"query": "What was Aurora Dynamics' revenue in 2025?", "document_ids": [doc_id], "top_k": 5},
        )
        assert r2.json()["metadata"]["cache_hit"] is True

        # Delete removes the document.
        r = await client.delete(f"/api/v1/documents/{doc_id}", headers=auth_headers(token))
        assert r.status_code == 200
        r = await client.get(f"/api/v1/documents/{doc_id}", headers=auth_headers(token))
        assert r.status_code == 404

    async def test_retrieval_finds_relevant_page(self, api_app, report_pdf_bytes):
        """With deterministic embeddings, the net-income question must surface
        page 2 content in the top candidates."""
        client, container, fake_llm = api_app
        _, token = await register_and_login(client)
        doc_id = await _upload_and_wait_ready(client, container, token, report_pdf_bytes)

        fake_llm.responder = "Net income reached 540 million dollars [1]."
        r = await client.post(
            "/api/v1/query",
            headers=auth_headers(token),
            json={"query": "net income 2025", "document_ids": [doc_id], "top_k": 3},
        )
        payload = r.json()
        assert payload["sources"], "expected retrieval hits"
        top_pages = [s["page"] for s in payload["sources"]]
        assert 2 in top_pages[:2], f"expected page 2 among top hits, got {top_pages}"

    async def test_query_without_documents_hint(self, api_app):
        client, _container, _llm = api_app
        _, token = await register_and_login(client)
        r = await client.post("/api/v1/query", headers=auth_headers(token), json={"query": "anything"})
        assert r.status_code == 200
        assert "don't have enough information" in r.json()["answer"]


class TestIngestionRobustness:
    async def test_corrupt_pdf_rejected_at_upload(self, api_app):
        client, _container, _llm = api_app
        _, token = await register_and_login(client)
        r = await client.post(
            "/api/v1/documents",
            headers=auth_headers(token),
            files={"file": ("bad.pdf", CORRUPT_PDF, "application/pdf")},
        )
        assert r.status_code == 415
        assert r.json()["error"]["code"] == "invalid_file"

    async def test_corrupt_pdf_fails_with_error_message(self, api_app, sample_pdf_bytes):
        client, container, _llm = api_app
        _, token = await register_and_login(client)
        upload = await upload_pdf(client, token, sample_pdf_bytes, "bad.pdf")
        doc_id = upload["document_id"]
        await _corrupt_stored_blob(container, doc_id)
        for _ in range(10):
            await drain_worker(container)
            r = await client.get(f"/api/v1/documents/{doc_id}/status", headers=auth_headers(token))
            status = r.json()["status"]
            if status == "FAILED":
                assert r.json()["error_message"]
                return
        raise AssertionError("corrupt pdf should FAIL permanently")

    async def test_not_a_pdf_rejected_at_upload(self, api_app):
        client, _container, _llm = api_app
        _, token = await register_and_login(client)
        r = await client.post(
            "/api/v1/documents",
            headers=auth_headers(token),
            files={"file": ("x.pdf", b"\x00\x01binary garbage", "application/pdf")},
        )
        assert r.status_code == 415

    async def test_duplicate_upload_rejected(self, api_app, report_pdf_bytes):
        client, container, _llm = api_app
        _, token = await register_and_login(client)
        first = await upload_pdf(client, token, report_pdf_bytes)
        await drain_worker(container)
        r = await client.post(
            "/api/v1/documents",
            headers=auth_headers(token),
            files={"file": ("aurora.pdf", report_pdf_bytes, "application/pdf")},
        )
        assert r.status_code == 409
        assert r.json()["error"]["details"]["document_id"] == first["document_id"]

    async def test_reingestion_is_idempotent(self, api_app, report_pdf_bytes):
        """Running the worker twice must not duplicate chunks or vectors."""
        client, container, _llm = api_app
        _, token = await register_and_login(client)
        doc_id = await _upload_and_wait_ready(client, container, token, report_pdf_bytes)

        r = await client.get(f"/api/v1/documents/{doc_id}", headers=auth_headers(token))
        chunk_count = r.json()["chunk_count"]

        # Force another run through the pipeline (retry path reuses job).
        await drain_worker(container)
        await drain_worker(container)
        r = await client.get(f"/api/v1/documents/{doc_id}", headers=auth_headers(token))
        assert r.json()["chunk_count"] == chunk_count

        # Vector count matches chunk count (no duplicates).
        doc_uuid_hex = doc_id.removeprefix("doc_")
        import uuid as uuid_mod

        from sqlalchemy import select

        from app.infrastructure.database.models import Document

        async with container.session_factory() as session:
            doc = (
                await session.execute(select(Document).where(Document.id == uuid_mod.UUID(hex=doc_uuid_hex)))
            ).scalar_one()
            ns = doc.user_id.hex
        assert await container.vector_store.count(ns) == chunk_count

    async def test_worker_retries_transient_failures(self, api_app, tmp_path, monkeypatch):
        client, container, _llm = api_app
        _, token = await register_and_login(client)
        report = make_pdf(["Retry me. " * 50], tmp_path / "retry.pdf").read_bytes()
        upload = await upload_pdf(client, token, report, "retry.pdf")

        # Fail vector indexing once, then let it succeed.
        original = container.vector_store.add_documents
        calls = {"n": 0}

        async def flaky(ns, records, vectors):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("simulated chroma outage")
            return await original(ns, records, vectors)

        monkeypatch.setattr(container.vector_store, "add_documents", flaky)
        doc_id = upload["document_id"]
        for _ in range(10):
            await drain_worker(container)
            r = await client.get(f"/api/v1/documents/{doc_id}/status", headers=auth_headers(token))
            status = r.json()["status"]
            if status == "READY":
                break
        else:
            raise AssertionError("document never became READY after transient failure")
        assert calls["n"] >= 2, "expected at least two indexing attempts"
        # Job shows retry history.
        r = await client.get(f"/api/v1/documents/{doc_id}/status", headers=auth_headers(token))
        assert r.json()["job"]["attempts"] >= 1
