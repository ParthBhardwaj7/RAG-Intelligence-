# Performance test report

Date: 2026-10-19. Host: one local API process on `http://127.0.0.1:8000`, offline chat, deterministic embeddings, test Postgres/Redis/Chroma. Locust 2.46.6, 25 second runs, mixed `QueryUser` and `IngestionUser`. Zero HTTP failures in all three runs.

| Users | Mix | Requests | Failures | Throughput | Query samples |
|---|---|---|---|---|---|
| 1 | 1 query user | 25 | 0 | 1.07 req/s | n=10, avg 445 ms, min 39, max 3649, p50 110, p95 3600 (one cold outlier) |
| 10 | 7 query, 3 ingest | 154 | 0 | 6.58 req/s | n=33, avg 140 ms, min 41, max 325, p50 120, p95 280, p99 330 |
| 25 | 19 query, 6 ingest | 35 | 0 | 1.85 req/s | No query samples. The window was spent in registration and login. |

Auth cost at 25 users: register n=25, avg 11908 ms, min 5995, max 17052, p50 15000. Login n=10, p50 12000. bcrypt cost 12 is the bottleneck, not retrieval. This report does not claim query latency at 25, 50, or 100 users.

At 10 users, register p50 was about 6900 ms and login p50 about 5100 ms. Those calls succeeded.

## Other timings from this session

- Full pytest after the follow-up fixes: 140 passed in about 96s. An earlier run of the same count took about 175s.
- Playwright: about 1.1 min for 6 tests.
- Live ingestion of a one-page PDF: job duration about 3.4–4.0s, almost all of it Chroma index time. Hash embed time was about 1–2 ms.
- Live grounded generation: about 0.9–1.0s pipeline latency, retrieval about 60 ms, rerank under 1 ms (one candidate, reranker did not spend a model call).
- Redis-down rate limit: about 0.4s socket timeout per call, then the in-memory decision. Five checks took about 8s because each attempt waited on the dead port.

## Not run

No 50-user or 100-user Locust run in this session. The older README table (50 users, query p50 2.7s) is a previous offline run and is not repeated here as a new measurement.
