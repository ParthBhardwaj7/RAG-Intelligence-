"""Queries with no document filter keep their BM25 leg, scoped to the caller.

Regression: KeywordRetriever returned [] whenever `document_ids` was empty, so
the default "search all my documents" query (the UI and API default) silently
ran dense-only even with strategy=hybrid.
"""

from __future__ import annotations

import pytest

from tests.conftest import auth_headers, make_pdf, register_and_login
from tests.e2e.test_full_flow import _upload_and_wait_ready

pytestmark = pytest.mark.e2e


def _doc_ids(stage: list[dict]) -> set[str]:
    return {hit["document_id"] for hit in stage}


class TestKeywordScopeWithoutDocumentFilter:
    async def test_unfiltered_query_returns_keyword_hits_only_from_own_documents(self, api_app, tmp_path):
        client, container, _llm = api_app
        _, token_a = await register_and_login(client)
        _, token_b = await register_and_login(client)

        pdf_a = make_pdf(
            ["Aurora Dynamics reported total revenue of 4.2 billion dollars in fiscal year 2025."],
            tmp_path / "a.pdf",
        ).read_bytes()
        pdf_b = make_pdf(
            ["Zephyrine Logistics reported total revenue of 7.7 billion dollars in fiscal year 2025."],
            tmp_path / "b.pdf",
        ).read_bytes()
        doc_a = await _upload_and_wait_ready(client, container, token_a, pdf_a, filename="a.pdf")
        doc_b = await _upload_and_wait_ready(client, container, token_b, pdf_b, filename="b.pdf")

        for document_ids in ([], None):
            body: dict = {"query": "total revenue fiscal year", "strategy": "hybrid"}
            if document_ids is not None:
                body["document_ids"] = document_ids
            r = await client.post("/api/v1/query/inspect", headers=auth_headers(token_a), json=body)
            assert r.status_code == 200, r.text
            stages = r.json()["stages"]
            assert stages["keyword"], "unfiltered hybrid query lost its keyword leg"
            assert _doc_ids(stages["keyword"]) == {doc_a}
            for stage in ("dense", "keyword", "fused"):
                assert doc_b not in _doc_ids(stages[stage])

        # Keyword-only strategy without a filter answers from the user's documents.
        r = await client.post(
            "/api/v1/query/inspect",
            headers=auth_headers(token_b),
            json={"query": "Zephyrine revenue", "strategy": "keyword"},
        )
        assert r.status_code == 200, r.text
        assert _doc_ids(r.json()["stages"]["keyword"]) == {doc_b}

        # Tenant B searching for a term that only exists in tenant A's document gets nothing.
        r = await client.post(
            "/api/v1/query/inspect",
            headers=auth_headers(token_b),
            json={"query": "Aurora Dynamics", "strategy": "keyword"},
        )
        assert r.status_code == 200, r.text
        assert r.json()["stages"]["keyword"] == []

    async def test_explicit_document_ids_still_restrict_keyword_search(self, api_app, tmp_path):
        client, container, _llm = api_app
        _, token = await register_and_login(client)
        first = make_pdf(["Quarterly revenue for the northern region was strong."], tmp_path / "n.pdf").read_bytes()
        second = make_pdf(["Quarterly revenue for the southern region was weak."], tmp_path / "s.pdf").read_bytes()
        doc_n = await _upload_and_wait_ready(client, container, token, first, filename="n.pdf")
        doc_s = await _upload_and_wait_ready(client, container, token, second, filename="s.pdf")

        r = await client.post(
            "/api/v1/query/inspect",
            headers=auth_headers(token),
            json={"query": "quarterly revenue region", "strategy": "keyword", "document_ids": [doc_n]},
        )
        assert r.status_code == 200, r.text
        assert _doc_ids(r.json()["stages"]["keyword"]) == {doc_n}

        r = await client.post(
            "/api/v1/query/inspect",
            headers=auth_headers(token),
            json={"query": "quarterly revenue region", "strategy": "keyword"},
        )
        assert r.status_code == 200, r.text
        assert _doc_ids(r.json()["stages"]["keyword"]) == {doc_n, doc_s}
