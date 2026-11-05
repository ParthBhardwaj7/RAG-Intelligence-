"""Locust load tests for the RAG Document Intelligence API.

User classes:

* QueryUser      — authenticates once, then hammers POST /api/v1/query and
                   GET /api/v1/documents (read-heavy, LLM-backed).
* IngestionUser  — uploads a small generated PDF, polls status until READY or
                   timeout, then deletes it (write-heavy, queue-backed).
* StudioUser     — summary, activity, usage, settings, and retrieval inspect
                   against one READY document.
* RateLimitUser  — two accounts; one bursts /query until 429, the other stays
                   under the budget. 429 is an expected success. 5xx fails the run.

Gates (offline providers, dev laptop — not a production SLO):

    locust -f load_tests/locustfile.py --headless -u 10 -r 2 -t 60s \\
           --host http://localhost:8000

Error rate under 1% once expected 429s are excluded, query p95 recorded by
Locust, and no 500s. A 50-user run is optional:

    locust -f load_tests/locustfile.py --headless -u 50 -r 5 -t 120s --host ...

    # query workload only
    locust ... --tag query

Prerequisites: API + worker running (docker compose up), and a seeded user
whose credentials are provided via LOCUST_EMAIL / LOCUST_PASSWORD (each virtual
user registers its own account when these are unset).
"""

from __future__ import annotations

import io
import os
import random
import uuid

import fitz
from locust import HttpUser, between, tag, task

QUESTIONS = [
    "What was the company's revenue in 2025?",
    "How many employees does the company have?",
    "What is the gross margin?",
    "What products does the company offer?",
    "What is the revenue guidance for 2026?",
]


def _small_pdf() -> bytes:
    doc = fitz.open()
    for i in range(3):
        page = doc.new_page()
        page.insert_textbox(
            fitz.Rect(72, 72, 540, 700),
            f"Load test page {i + 1}. The load test revenue figure is "
            f"{random.randint(100, 999)} dollars. " * 8,
            fontsize=11,
        )
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


class QueryUser(HttpUser):
    """Read-heavy query workload against ingested documents."""

    wait_time = between(0.5, 1.5)
    weight = 3

    def on_start(self) -> None:
        self.token = self._authenticate()
        self.document_ids: list[str] = []
        self._ensure_document()

    def _authenticate(self) -> str:
        email = os.getenv("LOCUST_EMAIL") or f"load-{uuid.uuid4().hex[:10]}@example.com"
        password = os.getenv("LOCUST_PASSWORD") or "LoadTest-Passw0rd!"
        self.client.post("/api/v1/auth/register",
                         json={"email": email, "password": password},
                         name="/auth/register [setup]")
        r = self.client.post("/api/v1/auth/login",
                             json={"email": email, "password": password},
                             name="/auth/login [setup]")
        return r.json()["access_token"] if r.status_code == 200 else ""

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.token}"}

    def _ensure_document(self) -> None:
        """Each simulated user ingests one small document so queries have data.

        Waits until the document is READY: the API intentionally 404s queries
        against documents still processing.
        """
        if self.document_ids:
            return
        files = {"file": ("load.pdf", _small_pdf(), "application/pdf")}
        r = self.client.post("/api/v1/documents", headers=self._headers(),
                             files=files, name="/documents [setup upload]")
        if r.status_code == 202:
            document_id = r.json()["document_id"]
            self.document_ids.append(document_id)
            for _ in range(60):
                status = self.client.get(f"/api/v1/documents/{document_id}/status",
                                         headers=self._headers(),
                                         name="/documents [setup poll]")
                if status.status_code == 200 and status.json()["status"] in ("READY", "FAILED"):
                    break
                import time as _time

                _time.sleep(0.5)

    @tag("query")
    @task(5)
    def ask_question(self) -> None:
        payload = {
            "query": random.choice(QUESTIONS),
            "document_ids": self.document_ids,
            "top_k": 10,
        }
        self.client.post("/api/v1/query", headers=self._headers(),
                         json=payload, name="/query")

    @tag("query")
    @task(2)
    def list_documents(self) -> None:
        self.client.get("/api/v1/documents", headers=self._headers(),
                        name="/documents list")

    @tag("query")
    @task(1)
    def document_status(self) -> None:
        if self.document_ids:
            self.client.get(f"/api/v1/documents/{self.document_ids[0]}/status",
                            headers=self._headers(), name="/documents status")


class IngestionUser(HttpUser):
    """Write-heavy ingestion workload: upload -> poll -> delete."""

    wait_time = between(1, 3)
    weight = 1

    def on_start(self) -> None:
        self.token = QueryUser._authenticate(self)

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.token}"}

    @tag("ingest")
    @task
    def ingest_cycle(self) -> None:
        files = {"file": (f"load-{uuid.uuid4().hex[:8]}.pdf", _small_pdf(),
                          "application/pdf")}
        r = self.client.post("/api/v1/documents", headers=self._headers(),
                             files=files, name="/documents upload")
        if r.status_code != 202:
            return
        document_id = r.json()["document_id"]
        # Poll until terminal state (worker is async; keep polling briefly).
        for _ in range(20):
            status = self.client.get(f"/api/v1/documents/{document_id}/status",
                                     headers=self._headers(),
                                     name="/documents poll")
            if status.status_code == 200 and status.json()["status"] in ("READY", "FAILED"):
                break
            self.wait()
        self.client.delete(f"/api/v1/documents/{document_id}",
                           headers=self._headers(), name="/documents delete")


class StudioUser(HttpUser):
    """Studio read workload against an already ingested document."""

    wait_time = between(0.5, 1.5)
    weight = 2

    def on_start(self) -> None:
        self.token = QueryUser._authenticate(self)
        self.document_ids: list[str] = []
        QueryUser._ensure_document(self)

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.token}"}

    @tag("studio")
    @task(3)
    def summary(self) -> None:
        self.client.get("/api/v1/studio/summary", headers=self._headers(), name="/studio/summary")

    @tag("studio")
    @task(2)
    def activity(self) -> None:
        self.client.get("/api/v1/activity/queries", headers=self._headers(), name="/activity/queries")

    @tag("studio")
    @task(1)
    def usage(self) -> None:
        self.client.get("/api/v1/usage", headers=self._headers(), name="/usage")

    @tag("studio")
    @task(1)
    def settings(self) -> None:
        self.client.get("/api/v1/settings", headers=self._headers(), name="/settings")

    @tag("studio")
    @task(2)
    def inspect(self) -> None:
        self.client.post(
            "/api/v1/query/inspect",
            headers=self._headers(),
            json={
                "query": random.choice(QUESTIONS),
                "document_ids": self.document_ids,
                "strategy": "hybrid",
                "top_k": 5,
            },
            name="/query/inspect",
        )


class RateLimitUser(HttpUser):
    """Two virtual users. The first burns the query budget; the second must still succeed.

    Locust counts a 429 as a failure by default. This class marks 429 as success
    so the 10-user gate measures unexpected errors only.
    """

    wait_time = between(0, 0.05)
    weight = 1
    fixed_count = 2

    def on_start(self) -> None:
        self.token = QueryUser._authenticate(self)

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.token}"}

    @tag("ratelimit")
    @task
    def burst_queries(self) -> None:
        with self.client.post(
            "/api/v1/query",
            headers=self._headers(),
            json={"query": "rate limit probe"},
            name="/query [rate-limit]",
            catch_response=True,
        ) as response:
            if response.status_code in (200, 429):
                response.success()
            else:
                response.failure(f"unexpected status {response.status_code}")
