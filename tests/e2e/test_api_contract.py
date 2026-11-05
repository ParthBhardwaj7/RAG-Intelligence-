"""HTTP contract tests for auth, documents, and query edges."""

from __future__ import annotations

import uuid

import pytest

from tests.conftest import auth_headers, make_pdf, register_and_login, upload_pdf
from tests.e2e.test_full_flow import _upload_and_wait_ready

pytestmark = pytest.mark.e2e


def _assert_error(response, status: int, code: str | None = None) -> dict:
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"error"}
    assert "code" in body["error"]
    assert "message" in body["error"]
    assert "Traceback" not in response.text
    assert "SELECT " not in response.text
    if code is not None:
        assert body["error"]["code"] == code
    return body


class TestAuthContract:
    async def test_register_and_login_edges(self, api_app):
        client, _container, _llm = api_app
        email = f"contract-{uuid.uuid4().hex[:8]}@example.com"
        created = await client.post(
            "/api/v1/auth/register",
            json={"email": email, "password": "Sup3rSecretPass!", "nickname": "ignored"},
        )
        assert created.status_code == 201, created.text
        assert created.json()["email"] == email

        duplicate = await client.post("/api/v1/auth/register", json={"email": email, "password": "Sup3rSecretPass!"})
        _assert_error(duplicate, 409, "already_exists")

        short = await client.post(
            "/api/v1/auth/register", json={"email": f"short-{email}", "password": "short"}
        )
        _assert_error(short, 422, "validation_error")
        long = await client.post("/api/v1/auth/register", json={"email": f"b-{email}", "password": "x" * 129})
        _assert_error(long, 422, "validation_error")
        invalid = await client.post(
            "/api/v1/auth/register", json={"email": "not-an-email", "password": "Sup3rSecretPass!"}
        )
        _assert_error(invalid, 422, "validation_error")

        logged = await client.post("/api/v1/auth/login", json={"email": email, "password": "Sup3rSecretPass!"})
        assert logged.status_code == 200
        assert logged.json()["token_type"] == "bearer"
        assert logged.json()["access_token"]

        wrong = await client.post("/api/v1/auth/login", json={"email": email, "password": "wrong-password"})
        unknown = await client.post(
            "/api/v1/auth/login", json={"email": f"missing-{email}", "password": "wrong-password"}
        )
        empty = await client.post("/api/v1/auth/login", json={"email": email, "password": ""})
        wrong_body = _assert_error(wrong, 401, "authentication_failed")
        unknown_body = _assert_error(unknown, 401, "authentication_failed")
        assert wrong_body["error"]["message"] == unknown_body["error"]["message"]
        _assert_error(empty, 422, "validation_error")

    async def test_token_edges(self, api_app):
        import time

        from app.core.security import create_access_token

        client, container, _llm = api_app
        missing = await client.get("/api/v1/documents")
        _assert_error(missing, 401, "authentication_failed")

        malformed = await client.get("/api/v1/documents", headers=auth_headers("not-a-jwt"))
        _assert_error(malformed, 401, "authentication_failed")

        minted = create_access_token(f"user_{uuid.uuid4().hex}", container.settings.auth)
        tampered = minted[:-4] + ("aaaa" if not minted.endswith("aaaa") else "bbbb")
        bad_sig = await client.get("/api/v1/documents", headers=auth_headers(tampered))
        _assert_error(bad_sig, 401, "authentication_failed")

        expired = create_access_token(
            f"user_{uuid.uuid4().hex}", container.settings.auth, extra_claims={"exp": int(time.time()) - 30}
        )
        _assert_error(
            await client.get("/api/v1/documents", headers=auth_headers(expired)), 401, "authentication_failed"
        )
        refresh = create_access_token(
            f"user_{uuid.uuid4().hex}", container.settings.auth, extra_claims={"type": "refresh"}
        )
        _assert_error(
            await client.get("/api/v1/documents", headers=auth_headers(refresh)), 401, "authentication_failed"
        )


class TestDocumentContract:
    async def test_upload_list_pagination_and_filename_sanitising(self, api_app, tmp_path):
        client, _container, _llm = api_app
        _email, token = await register_and_login(client)
        headers = auth_headers(token)
        first_bytes = make_pdf(["alpha revenue"], tmp_path / "alpha.pdf").read_bytes()
        second_bytes = make_pdf(["beta revenue"], tmp_path / "beta.pdf").read_bytes()

        uploaded = await upload_pdf(client, token, first_bytes, filename="../../secret.pdf")
        assert uploaded["document_id"].startswith("doc_")
        assert uploaded["job_id"].startswith("job_")
        assert uploaded["status"] == "UPLOADED"
        listed = await client.get(f"/api/v1/documents/{uploaded['document_id']}", headers=headers)
        assert listed.status_code == 200
        assert listed.json()["filename"] == "secret.pdf"
        assert ".." not in listed.json()["filename"]

        null_name = await upload_pdf(client, token, second_bytes, filename="evil\x00name.pdf")
        detail = await client.get(f"/api/v1/documents/{null_name['document_id']}", headers=headers)
        assert "\x00" not in detail.json()["filename"]
        assert "/" not in detail.json()["filename"]
        assert detail.json()["filename"].endswith(".pdf")

        long_name = ("d" * 40) + ".pdf"
        third = make_pdf(["gamma"], tmp_path / "gamma.pdf").read_bytes()
        stored = await upload_pdf(client, token, third, filename=long_name)
        stored_name = (await client.get(f"/api/v1/documents/{stored['document_id']}", headers=headers)).json()
        assert len(stored_name["filename"]) <= 180
        assert stored_name["filename"].endswith(".pdf")

        too_long = await client.post(
            "/api/v1/documents",
            headers=headers,
            files={
                "file": (
                    ("e" * 300) + ".pdf",
                    make_pdf(["delta"], tmp_path / "delta.pdf").read_bytes(),
                    "application/pdf",
                )
            },
        )
        _assert_error(too_long, 415, "invalid_file")

        page = await client.get("/api/v1/documents?limit=1&offset=0", headers=headers)
        assert page.status_code == 200
        body = page.json()
        assert body["limit"] == 1
        assert len(body["items"]) == 1
        assert body["total"] >= 3
        wide = await client.get("/api/v1/documents?limit=200", headers=headers)
        assert wide.status_code == 200
        past = await client.get("/api/v1/documents?limit=50&offset=500", headers=headers)
        assert past.status_code == 200
        assert past.json()["items"] == []
        assert past.json()["total"] == body["total"]
        _assert_error(await client.get("/api/v1/documents?limit=0", headers=headers), 422, "validation_error")
        _assert_error(await client.get("/api/v1/documents?limit=201", headers=headers), 422, "validation_error")
        ready = await client.get("/api/v1/documents?status=UPLOADED", headers=headers)
        assert ready.status_code == 200
        _assert_error(await client.get("/api/v1/documents?status=NOPE", headers=headers), 422, "validation_error")

    async def test_duplicate_hash_delete_and_cross_tenant(self, api_app, tmp_path):
        client, _container, _llm = api_app
        _email_a, token_a = await register_and_login(client)
        _email_b, token_b = await register_and_login(client)
        pdf = make_pdf(["shared bytes"], tmp_path / "shared.pdf").read_bytes()
        first = await upload_pdf(client, token_a, pdf, filename="shared.pdf")
        again = await client.post(
            "/api/v1/documents",
            headers=auth_headers(token_a),
            files={"file": ("shared.pdf", pdf, "application/pdf")},
        )
        _assert_error(again, 409, "already_exists")
        other = await upload_pdf(client, token_b, pdf, filename="shared.pdf")
        assert other["document_id"] != first["document_id"]

        removed = await client.delete(f"/api/v1/documents/{first['document_id']}", headers=auth_headers(token_a))
        assert removed.status_code == 200
        assert removed.json()["deleted"] is True
        _assert_error(
            await client.delete(f"/api/v1/documents/{first['document_id']}", headers=auth_headers(token_a)),
            404,
            "not_found",
        )


class TestQueryContract:
    async def test_validation_strategies_cache_and_scope(self, api_app, tmp_path):
        client, container, fake_llm = api_app
        _email, token = await register_and_login(client)
        headers = auth_headers(token)
        pages = ["Aurora revenue figure " * 80 for _ in range(6)]
        pdf = make_pdf(pages, tmp_path / "long.pdf").read_bytes()
        doc_id = await _upload_and_wait_ready(client, container, token, pdf, filename="long.pdf")

        pending = await upload_pdf(client, token, make_pdf(["not ready yet"], tmp_path / "pending.pdf").read_bytes())
        not_ready = await client.post(
            "/api/v1/query",
            headers=headers,
            json={"query": "What is pending?", "document_ids": [pending["document_id"]]},
        )
        _assert_error(not_ready, 404, "not_found")
        unscoped = await client.post("/api/v1/query", headers=headers, json={"query": "only ready documents"})
        # The pending document is not searched. Drain it later so it cannot leak into later asserts.
        assert unscoped.status_code == 200
        assert all(source["document_id"] != pending["document_id"] for source in unscoped.json()["sources"])

        for payload, status in (
            ({"query": ""}, 422),
            ({"query": "x" * 2001}, 422),
            ({"query": "ok", "top_k": 0}, 422),
            ({"query": "ok", "top_k": 51}, 422),
            ({"query": "ok", "document_ids": [doc_id] * 51}, 422),
            ({"query": "ok", "strategy": "semantic"}, 422),
        ):
            _assert_error(await client.post("/api/v1/query", headers=headers, json=payload), status, "validation_error")

        edges = await client.post(
            "/api/v1/query", headers=headers, json={"query": "a", "top_k": 1, "document_ids": [doc_id]}
        )
        assert edges.status_code == 200
        long_q = await client.post(
            "/api/v1/query", headers=headers, json={"query": "b" * 2000, "top_k": 50, "document_ids": [doc_id]}
        )
        assert long_q.status_code == 200
        many = await client.post(
            "/api/v1/query", headers=headers, json={"query": "revenue", "document_ids": [doc_id] * 50}
        )
        assert many.status_code == 200, many.text
        _assert_error(
            await client.post(
                "/api/v1/query", headers=headers, json={"query": "revenue", "document_ids": ["doc_missing"]}
            ),
            404,
            "not_found",
        )

        fake_llm.responder = "Revenue was recorded in the report [1]."
        for strategy in ("dense", "keyword", "hybrid"):
            asked = await client.post(
                "/api/v1/query",
                headers=headers,
                json={"query": f"What revenue appears? {strategy}", "document_ids": [doc_id], "strategy": strategy},
            )
            assert asked.status_code == 200, asked.text
            meta = asked.json()["metadata"]
            for field in ("latency_ms", "retrieval_count", "reranked_count", "model", "cache_hit"):
                assert field in meta
            if asked.json()["sources"]:
                assert asked.json()["sources"][0]["page"] >= 1

        reranked = await client.post(
            "/api/v1/query",
            headers=headers,
            json={"query": "revenue figures please", "document_ids": [doc_id], "top_k": 10, "rerank": True},
        )
        plain = await client.post(
            "/api/v1/query",
            headers=headers,
            json={"query": "revenue figures please unique", "document_ids": [doc_id], "top_k": 10, "rerank": False},
        )
        assert reranked.status_code == 200 and plain.status_code == 200
        assert plain.json()["metadata"]["reranked_count"] != reranked.json()["metadata"]["reranked_count"]

        fake_llm.responder = "CACHE SENTINEL revenue [1]."
        first = await client.post(
            "/api/v1/query", headers=headers, json={"query": "Cache sentinel revenue?", "document_ids": [doc_id]}
        )
        second = await client.post(
            "/api/v1/query", headers=headers, json={"query": "Cache sentinel revenue?", "document_ids": [doc_id]}
        )
        assert first.status_code == 200 and second.status_code == 200
        assert first.json()["metadata"]["cache_hit"] is False
        assert second.json()["metadata"]["cache_hit"] is True

        _email_b, token_b = await register_and_login(client)
        foreign = await client.post(
            "/api/v1/query",
            headers=auth_headers(token_b),
            json={"query": "Cache sentinel revenue?", "document_ids": [doc_id]},
        )
        _assert_error(foreign, 404, "not_found")
        own = await client.post(
            "/api/v1/query", headers=auth_headers(token_b), json={"query": "Cache sentinel revenue?"}
        )
        assert own.status_code == 200
        assert own.json()["metadata"]["cache_hit"] is False
        assert "CACHE SENTINEL" not in own.json()["answer"]
