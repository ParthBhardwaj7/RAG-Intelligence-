"""Studio API coverage: tenant-scoped chunks, activity, inspect, usage, settings."""

from __future__ import annotations

import pytest

from tests.conftest import auth_headers, register_and_login
from tests.e2e.test_full_flow import _upload_and_wait_ready

pytestmark = pytest.mark.e2e


class TestStudioApi:
    async def test_summary_chunks_inspect_and_isolation(self, api_app, sample_pdf_bytes):
        client, container, fake_llm = api_app
        _email_a, token_a = await register_and_login(client, email=None)
        doc_id = await _upload_and_wait_ready(client, container, token_a, sample_pdf_bytes, filename="aurora.pdf")

        chunks = await client.get(f"/api/v1/documents/{doc_id}/chunks", headers=auth_headers(token_a))
        assert chunks.status_code == 200, chunks.text
        body = chunks.json()
        assert body["total"] > 0
        assert body["items"][0]["text"]
        assert body["items"][0]["page"] >= 1

        jobs = await client.get(f"/api/v1/documents/{doc_id}/jobs", headers=auth_headers(token_a))
        assert jobs.status_code == 200, jobs.text
        assert jobs.json()["items"]

        # The answer must be grounded in sample_pdf_bytes (Eiffel Tower / photosynthesis):
        # the citation verifier rewrites claims whose figures are not in the cited block.
        fake_llm.responder = "The Eiffel Tower was completed in 1889 [1]."
        asked = await client.post(
            "/api/v1/query",
            headers=auth_headers(token_a),
            json={"query": "When was the Eiffel Tower completed?", "document_ids": [doc_id]},
        )
        assert asked.status_code == 200, asked.text

        summary = await client.get("/api/v1/studio/summary", headers=auth_headers(token_a))
        assert summary.status_code == 200, summary.text
        assert summary.json()["documents"]["ready"] >= 1
        assert summary.json()["queries"]["total"] >= 1

        activity = await client.get("/api/v1/activity/queries", headers=auth_headers(token_a))
        assert activity.status_code == 200
        query_id = activity.json()["items"][0]["query_id"]
        detail = await client.get(f"/api/v1/activity/queries/{query_id}", headers=auth_headers(token_a))
        assert detail.status_code == 200
        assert "1889" in detail.json()["answer"]

        inspected = await client.post(
            "/api/v1/query/inspect",
            headers=auth_headers(token_a),
            json={"query": "What was revenue in 2025?", "document_ids": [doc_id], "strategy": "hybrid"},
        )
        assert inspected.status_code == 200, inspected.text
        stages = inspected.json()["stages"]
        assert "dense" in stages and "keyword" in stages and "fused" in stages

        usage = await client.get("/api/v1/usage", headers=auth_headers(token_a))
        assert usage.status_code == 200
        assert usage.json()["cost_is_estimate"] is True
        assert usage.json()["actual_provider_spend_usd"] == 0.0

        settings = await client.get("/api/v1/settings", headers=auth_headers(token_a))
        assert settings.status_code == 200
        payload = settings.json()
        assert payload["llm_provider"] == "offline"
        assert "api_key" not in payload
        assert payload["mutable"] is False

        _email_b, token_b = await register_and_login(client)
        foreign = await client.get(f"/api/v1/documents/{doc_id}/chunks", headers=auth_headers(token_b))
        assert foreign.status_code == 404
        foreign_jobs = await client.get(f"/api/v1/documents/{doc_id}/jobs", headers=auth_headers(token_b))
        assert foreign_jobs.status_code == 404
        foreign_summary = await client.get("/api/v1/studio/summary", headers=auth_headers(token_b))
        assert foreign_summary.json()["documents"]["total"] == 0

    async def test_pagination_inspect_usage_and_evaluation_guards(self, api_app, sample_pdf_bytes):
        client, container, fake_llm = api_app
        _email_a, token_a = await register_and_login(client)
        headers = auth_headers(token_a)
        doc_id = await _upload_and_wait_ready(client, container, token_a, sample_pdf_bytes, filename="aurora.pdf")

        _assert_status = await client.get(f"/api/v1/documents/{doc_id}/chunks?limit=0", headers=headers)
        assert _assert_status.status_code == 422
        assert (await client.get(f"/api/v1/documents/{doc_id}/chunks?limit=201", headers=headers)).status_code == 422
        page = await client.get(f"/api/v1/documents/{doc_id}/chunks?limit=1&offset=0", headers=headers)
        assert page.status_code == 200
        assert page.json()["total"] > 0
        assert len(page.json()["items"]) == 1
        assert page.json()["items"][0]["page"] >= 1
        assert page.json()["items"][0]["text"]
        past = await client.get(f"/api/v1/documents/{doc_id}/chunks?limit=10&offset=10000", headers=headers)
        assert past.status_code == 200
        assert past.json()["items"] == []

        jobs = await client.get(f"/api/v1/documents/{doc_id}/jobs", headers=headers)
        assert jobs.status_code == 200
        assert "attempts" in jobs.json()["items"][0]
        assert "stage_timings" in jobs.json()["items"][0]

        fake_llm.responder = "Revenue was 4.2 billion dollars [1]."
        asked = await client.post(
            "/api/v1/query", headers=headers, json={"query": "What was revenue in 2025?", "document_ids": [doc_id]}
        )
        assert asked.status_code == 200
        activity = await client.get("/api/v1/activity/queries?limit=1", headers=headers)
        assert activity.status_code == 200
        assert activity.json()["total"] >= 1
        query_id = activity.json()["items"][0]["query_id"]
        assert (await client.get("/api/v1/activity/queries?limit=0", headers=headers)).status_code == 422
        empty = await client.get("/api/v1/activity/queries?offset=10000", headers=headers)
        assert empty.status_code == 200
        assert empty.json()["items"] == []

        expected_stages = {"hybrid": "fused", "dense": "dense", "keyword": "keyword"}
        for strategy, stage in expected_stages.items():
            inspected = await client.post(
                "/api/v1/query/inspect",
                headers=headers,
                json={"query": "What was revenue in 2025?", "document_ids": [doc_id], "strategy": strategy},
            )
            assert inspected.status_code == 200, inspected.text
            assert stage in inspected.json()["stages"]

        usage = await client.get("/api/v1/usage", headers=headers)
        assert usage.status_code == 200
        usage_body = usage.json()
        for key in ("query_count", "input_tokens", "output_tokens", "by_model", "series", "cost_is_estimate"):
            assert key in usage_body
        assert usage_body["cost_is_estimate"] is True

        settings = await client.get("/api/v1/settings", headers=headers)
        assert settings.json()["mutable"] is False
        secret = container.settings.auth.jwt_secret
        assert secret not in settings.text
        assert "api_key" not in settings.text
        assert "GROQ_API_KEY" not in settings.text

        _email_b, token_b = await register_and_login(client)
        foreign_headers = auth_headers(token_b)
        assert (await client.get(f"/api/v1/activity/queries/{query_id}", headers=foreign_headers)).status_code == 404
        leaked = await client.post(
            "/api/v1/query/inspect",
            headers=foreign_headers,
            json={"query": "What was revenue in 2025?", "document_ids": [doc_id], "strategy": "hybrid"},
        )
        assert leaked.status_code == 404

        reports = await client.get("/api/v1/evaluation/reports", headers=headers)
        assert reports.status_code == 200
        names = [item["name"] for item in reports.json()["reports"]]
        assert "retrieval_eval.json" in names
        known = await client.get("/api/v1/evaluation/reports/retrieval_eval.json", headers=headers)
        assert known.status_code == 200
        assert "strategies" in known.json() or "recall@5" in known.text

        for unsafe in ("../.env", "..%2F..%2F.env", "retrieval_eval.json/../../.env"):
            blocked = await client.get(f"/api/v1/evaluation/reports/{unsafe}", headers=headers)
            assert blocked.status_code != 200 or secret not in blocked.text
            assert "Traceback" not in blocked.text
            if blocked.status_code == 200:
                assert "AUTH_JWT_SECRET" not in blocked.text
            else:
                assert blocked.status_code in (400, 404)

        _ensure_eval_fixture()
        offline = await client.post("/api/v1/evaluation/runs", headers=headers, json={"mode": "offline"})
        assert offline.status_code == 200, offline.text
        assert "citation_precision" in offline.json()
        assert offline.json()["retrieval_report"]
        live = await client.post("/api/v1/evaluation/runs", headers=headers, json={"mode": "live"})
        assert live.status_code == 422
        assert "GROQ_API_KEY" in live.json()["error"]["message"] or "OPENAI_API_KEY" in live.json()["error"]["message"]
        invalid = await client.post("/api/v1/evaluation/runs", headers=headers, json={"mode": "banana"})
        assert invalid.status_code == 422


def _ensure_eval_fixture() -> None:
    import importlib.util
    from pathlib import Path

    pdf = Path("evaluation/dataset/aurora_report.pdf")
    if pdf.exists():
        return
    spec = importlib.util.spec_from_file_location("generate_eval_fixture", Path("scripts/generate_eval_fixture.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.build_fixture_pdf(pdf)
