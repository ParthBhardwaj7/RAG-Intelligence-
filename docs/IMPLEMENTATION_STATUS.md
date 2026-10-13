# Implementation Status

Last updated: 2026-10-03. This document tracks what is actually built, what is
actually tested, and what requires external credentials or infrastructure.

Legend: ✅ implemented + tested here · 🟡 implemented, verified with limited
scope (needs credentials/infra to go further) · ❌ not done.

## Phases

| Phase | Scope | Status |
|---|---|---|
| 1 Foundation | FastAPI app factory, pydantic-settings, JSON logging, global exception handling, CORS, request-id middleware, body-size limit, `/health`, `/ready`, OpenAPI, Prometheus `/metrics` | ✅ |
| 2 Database | SQLAlchemy 2 async models (users, documents, ingestion_jobs, chunks, queries), repositories, Alembic migration `0001_initial` run against PostgreSQL 16 | ✅ |
| 3 Document API | upload (202 async), list, detail, status, delete; PDF validation (MIME + magic + size + page count); SHA-256 dedupe with 409 | ✅ |
| 4 Object storage | `ObjectStorage` interface; `LocalFileStorage` (traversal-safe) + `S3Storage` (boto3, SSE); factory | ✅ local tested · 🟡 S3 requires bucket creds (unit-tested paths only) |
| 5 PDF ingestion | PyMuPDF parser: per-page extraction, normalisation, empty/scanned page recording, corrupt/encrypted/oversize handling, metadata allow-list, injection scoring | ✅ |
| 6 Chunking | Strategy interface; `FixedSizeChunker`, `RecursiveCharacterChunker`; deterministic chunk ids; factory; overlap/size config | ✅ (Semantic/ParentChild left as documented extensions) |
| 7 Embeddings | `EmbeddingProvider`; OpenAI provider (batching, tenacity retry, 429 handling, cost tracking); deterministic offline provider; Redis embedding cache (content-hash reuse) | ✅ offline tested · 🟡 OpenAI path requires `OPENAI_API_KEY` |
| 8 ChromaDB | `VectorStore` interface; HTTP client with lazy connect; cosine space; per-tenant collections; upsert (idempotent); metadata filters; tenant-isolation test | ✅ |
| 9 Retrieval | `Retriever` interface; `DenseRetriever`; top_k / similarity / document filters configurable | ✅ |
| 10 Hybrid | `KeywordRetriever` (BM25 via rank-bm25 over DB chunks); `HybridRetriever` with weighted RRF fusion; graceful dense-only degradation | ✅ |
| 11 Reranking | `Reranker` interface; `LLMReranker` (batched JSON scoring, graceful degradation); `NoopReranker`; candidate/final counts configurable | ✅ |
| 12 LLM | `LLMProvider`; OpenAI chat provider (retry, timeout, token + cost tracking); fake provider | ✅ offline tested · 🟡 OpenAI requires creds |
| 13 RAG pipeline | cache → embed → retrieve → rerank → context budget → hardened prompt → generate → citations; no-context fallback answer; full metadata | ✅ |
| 14 Citations | marker extraction, out-of-range stripping, provenance fallback, per-source page/chunk/score/snippet | ✅ |
| 15 Async ingestion | Redis Streams queue (consumer groups, XAUTOCLAIM recovery, retry zset with exponential backoff); worker process; idempotent pipeline; permanent-vs-transient failure classes; DEAD state | ✅ |
| 16 Redis | queue, query cache, embedding cache, rate limiting; Postgres remains source of truth | ✅ |
| 17 Caching | query cache keyed by (version, user, model, retrieval config, doc ids + content hashes, query); per-user isolation | ✅ |
| 18 Auth | register/login (bcrypt cost 12), JWT HS256, ownership checks on every document/query operation; cross-user tests | ✅ |
| 19 Security | rate limiting (Redis, per-route, in-memory fallback), security headers, injection defences (flagging + delimiters + prompt hardening + citation validation), path traversal tests, no stack traces, pip-audit in CI | ✅ |
| 20 Langfuse | trace per query: cache → embedding → retrieval (scores) → rerank → prompt → generation (usage/cost); content truncation; no-op without creds | 🟡 wired + interface-tested; live export requires Langfuse keys |
| 21 Logging | structlog JSON, request ids, worker job/stage fields, secret redaction | ✅ |
| 22 Metrics | request RED metrics, ingestion counters, queue depth, stage durations, retrieval/rerank/LLM latency, token + cost counters, cache hit/miss | ✅ |
| 23 Evaluation | deterministic fixture PDF + 16-question dataset; retrieval runner (Recall/Precision/MRR/NDCG); generation runner (citation correctness; LLM-judge requires creds and is reported `null`, never faked) | ✅ |
| 24 Benchmark | 5 chunking configurations benchmarked; `evaluation/reports/chunking_benchmark.json` + `docs/BENCHMARKS.md` from actual runs | ✅ |
| 25 Testing | 135 tests: 82 unit, 29 integration (real Postgres/Redis/Chroma), 8 e2e, 16 security — all passing | ✅ |
| 26 Load testing | Locust workloads (query + ingestion); actual 10- and 50-user runs with results committed; analysis in SYSTEM_DESIGN | ✅ |
| 27 Docker | multi-stage non-root image with healthcheck — built and run-verified (health/ready/production-docs-off); compose for dev and test services | ✅ |
| 28 CI/CD | `ci.yml` (ruff, mypy, full pytest with service containers, pip-audit, docker build); `deploy.yml` (GHCR push → migrations → deploy → smoke test, gated on CI) | ✅ workflows written · 🟡 execution requires GitHub remote |
| 29 Railway | runbook: services, env matrix, migrations, health checks, rollback (`docs/DEPLOYMENT.md`) | 🟡 documented, not executed against a live Railway account |
| 30 Migrations | `alembic upgrade head` verified against real PostgreSQL; deploy step runs it; transactional/additive only | ✅ |
| 31 API docs | `docs/API.md` + generated OpenAPI | ✅ |
| 32 Design docs | HLD / LLD / SYSTEM_DESIGN with all 10 required sequence diagrams, failure-mode matrix, tradeoff log | ✅ |

## Actual test results (final full run)

```text
Unit tests:          82 passed
Integration tests:   29 passed   (real PostgreSQL, Redis, ChromaDB)
E2E tests:            8 passed   (upload → ingest → READY → query → citations → delete)
Security tests:      16 passed   (authz, injection, rate limits, malicious files)
Total:              135 passed
```

Lint: `ruff check` clean · Types: `mypy app` clean (92 files) · Docker image:
`rag-document-intelligence:local` built and container verified live.

## External-service status (honest boundaries)

| Integration | State |
|---|---|
| PostgreSQL / Redis / ChromaDB | ✅ tested live here and in CI config |
| OpenAI embeddings + chat | 🟡 implemented, tenacity/retry/cost logic unit-tested with fakes; live calls require `OPENAI_API_KEY` |
| Langfuse | 🟡 implemented with no-op fallback; live export requires keys |
| S3 storage | 🟡 implemented on boto3; live requires bucket credentials |
| Railway deploy | 🟡 runbook + CI/CD prepared; not executed from this environment |

## Known limitations

See `README.md` → *Known limitations* (offline mode semantics, in-memory BM25
scale ceiling, single-node Chroma, rate-limit fail-open, LLM-rerank latency).

## Engineering notes

* A previous flaky full-suite run was traced to stray local `run_worker`
  processes consuming the shared Redis stream; tests now use a dedicated
  stream key (`INGEST_STREAM_KEY=test:ingestion:jobs`) and the incident is
  documented in TROUBLESHOOTING.
* SQLAlchemy identity-map staleness after bulk `UPDATE` was caught by
  integration tests; repository reads use fresh SELECTs.
