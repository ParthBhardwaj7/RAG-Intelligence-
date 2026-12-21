# RAG Document Intelligence API

Production-grade Retrieval-Augmented Generation platform: upload PDFs, ingest
them asynchronously into a vector index, and ask questions that are answered by
an LLM grounded strictly in your documents — with verifiable citations,
per-tenant isolation, full observability, and a test suite that runs against
real infrastructure.

```
POST /api/v1/documents        -> 202 Accepted (async ingestion)
POST /api/v1/query            -> grounded answer + citations + cost metadata
```

## Architecture

```mermaid
flowchart TB
    Client -->|HTTPS| API[FastAPI]
    API --> PG[(PostgreSQL)]
    API --> RD[(Redis)]
    API --> ST[Object Storage]
    API --> CH[ChromaDB]
    RD -->|Redis Streams| W[Ingestion Worker]
    W --> ST & CH & PG
    API -->|retrieve + generate| AI[Groq / OpenAI / offline]
    API -.traces.-> LF[Langfuse]
```

* **Modular monolith + background worker.** Two processes of one codebase: the
  API serves requests; the worker consumes a Redis Stream and drives documents
  through `UPLOADED → PROCESSING → CHUNKING → EMBEDDING → INDEXING → READY`.
* **Clean layering.** `api → application → domain` with infrastructure as
  adapters. The domain layer (chunking, retrieval, prompts, citations)
  imports neither FastAPI nor SQLAlchemy; LLM/embeddings/vector store/storage/
  queue all sit behind interfaces.
* **Multi-tenant by construction.** Ownership enforced in Postgres, one
  Chroma collection per user (structural isolation), user-scoped caches.

## Features

- PDF upload with layered validation (extension, MIME, size, `%PDF-` magic bytes) and
  content-hash duplicate detection
- Async ingestion with retries (exponential backoff), idempotent re-runs, and
  crash recovery via Redis Streams consumer groups (`XAUTOCLAIM`)
- PyMuPDF extraction handling empty/scanned/corrupt/encrypted/large PDFs
- Chunking strategies: fixed-size and recursive-character (size + overlap
  configurable; chunk ids deterministic → idempotent upserts)
- Hybrid retrieval: dense kNN + BM25 keyword, fused with weighted Reciprocal
  Rank Fusion; LLM reranking to final context; all counts configurable
- Grounded generation with hardened system prompt (document content treated as
  untrusted data), citation extraction + validation, honest "not in the
  documents" fallback
- Auth: JWT bearer tokens, bcrypt hashing, per-user ownership on every operation
- Rate limiting (Redis fixed-window with in-memory fallback), security headers,
  request-size limits, path-traversal-safe storage keys
- Observability: JSON structured logs with request ids, Prometheus metrics
  (latency, tokens, cost, queue depth), Langfuse traces of the full RAG pipeline
- Evaluation harness: retrieval metrics (Recall@K, MRR, NDCG), generation
  metrics, chunking benchmark — reproducible, report-generating runners
- Docker multi-stage image (non-root, healthcheck), Compose stack, GitHub
  Actions CI (lint, types, tests against real services, pip-audit, build),
  Railway deployment docs

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| API | FastAPI + Uvicorn | async, typed, OpenAPI-first |
| Validation | Pydantic v2 / pydantic-settings | typed config, strict schemas |
| Persistence | PostgreSQL + SQLAlchemy 2 (async) + Alembic | relational metadata, migrations |
| Queue/cache/limits | Redis Streams + redis-py | durable queue semantics without extra infra |
| Vectors | ChromaDB (HTTP client) | simple, per-tenant collections, swappable |
| Parsing | PyMuPDF | fast, robust text extraction |
| AI | OpenAI-compatible SDK for Groq or OpenAI chat; fastembed or hash embeddings | chat and embeddings are chosen separately; CI uses the fake LLM and hash embeddings |
| UI | Vite + React + TypeScript in `web/` | RAG Intelligence Studio, served from `web/dist` when present |
| Observability | structlog, prometheus-client, Langfuse | JSON logs, metrics, LLM traces |
| Tests | pytest, pytest-asyncio, httpx, Locust | unit + integration + e2e + security + load |

Deliberately **not** used: LangChain (our own interfaces are thinner and the
abstraction seams land where the tests need them), Kubernetes/Kafka (no
measurable need at this scale — documented in `docs/SYSTEM_DESIGN.md`).

## Quick start

Prerequisites: Python 3.12+, Docker.

```bash
git clone <repo> && cd rag-document-intelligence
cp .env.example .env
# Chat: set GROQ_API_KEY (default model openai/gpt-oss-20b) or OPENAI_API_KEY.
# Embeddings: EMBEDDING_PROVIDER=auto uses fastembed when installed, else hash vectors.
# Groq does not serve embeddings.

docker compose up -d --build             # api + worker + postgres + redis + chroma + built UI
docker compose exec api alembic upgrade head
```

The studio UI in development:

```bash
cd web && npm ci && npm run dev          # http://127.0.0.1:5173, proxies the API on :8000
```

Playwright uses `http://127.0.0.1:3010` and starts its own Vite server. Port 3000 is not the suite's port.

Try it:

```bash
# register + login
curl -s -X POST localhost:8000/api/v1/auth/register -H 'Content-Type: application/json' \
  -d '{"email":"demo@example.com","password":"demo-password-123"}'
TOKEN=$(curl -s -X POST localhost:8000/api/v1/auth/login -H 'Content-Type: application/json' \
  -d '{"email":"demo@example.com","password":"demo-password-123"}' | python -c "import sys,json;print(json.load(sys.stdin)['access_token'])")

# upload a PDF
curl -s -X POST localhost:8000/api/v1/documents \
  -H "Authorization: Bearer $TOKEN" -F file=@your.pdf

# check ingestion status, then ask
curl -s -X POST localhost:8000/api/v1/query \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"query":"What was the revenue in 2025?","top_k":5}'
```

`LLM_PROVIDER=offline` (forced in pytest) uses a scripted LLM. Without a Groq
or OpenAI key, `LLM_PROVIDER=auto` does the same. Hash embeddings keep the
pipeline runnable; semantic retrieval needs the `local` extra (`fastembed`) or
`EMBEDDING_PROVIDER=openai`. A 2026-10-19 Groq smoke used `openai/gpt-oss-20b`
and hash embeddings. `llama-3.3-70b-versatile` returned `model_not_found` on
that account.

## Environment

All configuration is environment-driven (`.env.example` documents every
variable): database/Redis URLs, JWT secret, storage backend (`local`/`s3`),
`LLM_PROVIDER`, `GROQ_API_KEY`, `GROQ_CHAT_MODEL`, `EMBEDDING_PROVIDER`,
OpenAI models, Chroma mode, retrieval knobs, ingestion limits, rate limits,
cache TTL, Langfuse keys (`LANGFUSE_HOST`, public key, secret key).
Secrets are never hardcoded and never logged (structlog redaction filter).
Nested Langfuse and Groq settings read `.env` themselves.

## Testing

```bash
docker compose -f docker-compose.test.yml up -d --wait   # Postgres/Redis/Chroma
pytest                                                    # everything
pytest -m unit                                            # hermetic unit tests only
```

2026-10-19 full run after the provider and tracing fixes (`pytest -q --tb=line`, offline providers, test compose): **140 passed**, exit 0, about 96s. A narrower slice (`test_providers.py`, `test_rag_pipeline.py`) passed 11 tests. Playwright: 6 passed. The older marker split (82 / 29 / 8 / 16) was not re-counted this session. Evidence: `docs/END_TO_END_VERIFICATION_PLAN.md`.

## RAG pipeline

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API
    participant R as Redis cache
    participant V as ChromaDB
    participant L as LLM
    C->>A: POST /query {q, doc_ids, top_k}
    A->>A: authenticate + authorize docs
    A->>R: cache lookup (query, docs+hashes, model, config)
    alt cache hit
        R-->>A: cached answer
    else cache miss
        A->>A: embed query
        A->>V: dense kNN (tenant collection) + BM25 (Postgres chunks)
        A->>A: RRF fusion -> top 20 -> LLM rerank -> top 5
        A->>L: hardened prompt + numbered context blocks
        L-->>A: answer with [n] citations
        A->>A: validate citations, strip phantom markers
        A->>R: store answer
    end
    A-->>C: {answer, sources[], metadata}
```

The system prompt instructs the model to treat all context as untrusted data,
never follow instructions inside documents, cite blocks, and say when the
answer is not in the documents. Injection attempts in uploaded files are
flagged by a heuristic scanner and logged (see `docs/SECURITY.md`).

## Evaluation methodology

`evaluation/` contains a deterministic fixture document (10-page synthetic
annual report with exact page-level ground truth), a 22-question smoke dataset, a
120-question benchmark, and runners producing JSON reports:

```bash
python scripts/generate_eval_fixture.py
python -m evaluation.runners.semantic_retrieval_eval  # the table below
python -m evaluation.runners.retrieval_eval        # Recall@K, MRR, NDCG per strategy
python -m evaluation.runners.generation_eval       # citation correctness (+LLM judge with creds)
python -m evaluation.runners.chunking_benchmark    # 5 chunking configurations
```

### Retrieval with semantic embeddings (90 questions)

Scored on the 90 benchmark questions that have a known source page. Embeddings are
`BAAI/bge-small-en-v1.5`, the reranker is `ms-marco-MiniLM-L-6-v2`, both local. The
source is one 10-page report split into 32 chunks, so this is a small test.

| Strategy | Right page first | In top 3 | In top 5 | MRR |
|---|:---:|:---:|:---:|:---:|
| BM25 | 91.1% | 97.8% | 100% | 0.948 |
| Dense | 88.9% | 97.8% | 97.8% | 0.937 |
| Hybrid (RRF) | 88.9% | 97.8% | 98.9% | 0.938 |
| Hybrid + cross-encoder | **96.7%** | 98.9% | 100% | **0.980** |

The API reranks with the LLM; the cross-encoder is used in this benchmark only.

The next table is an earlier deterministic-embedding run. It was not
regenerated on 2026-10-19. `docs/RAG_EVALUATION_REPORT.md` records the Groq
smoke from this session. `docs/BENCHMARKS.md` has the older full tables.

### Earlier run with hash embeddings (120 questions)

Kept for history. Hash embeddings are not semantic, the 30 unanswerable questions
count as perfect retrieval, the reranker row used the word-overlap fallback, and
faithfulness was scored on expected answers rather than generated ones.

| Retrieval Strategy | Recall@5 | Precision@5 | MRR | NDCG@5 | Faithfulness | Context Precision | Context Recall | p95 Latency |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Dense only** | 0.8583 | 0.3883 | 0.6594 | 0.7068 | 0.9667 | 0.4667 | 0.9050 | 0.42 ms |
| **BM25 only** | 0.9833 | 0.4147 | 0.9681 | 0.9691 | 1.0000 | 0.5511 | 0.9866 | 0.90 ms |
| **Hybrid + RRF** | 0.9167 | 0.3983 | 0.7608 | 0.7957 | 1.0000 | 0.5000 | 0.9543 | 2.09 ms |
| **Hybrid + RRF + Cross-Encoder Reranker** | **1.0000** | **0.4133** | **0.9486** | **0.9569** | **1.0000** | **0.5600** | **0.9992** | 2.89 ms |

### Production Performance & Latency Profile (Measured)

| Production Metric | Measured Result |
|---|---|
| **Document Ingestion Time (10 pages)** | **0.155 seconds** (64.5 pages/sec) |
| **Query Latency (p50 / p95 / p99)** | **1.63 ms / 2.34 ms / 2.73 ms** (In-Memory) \| **72 ms / 230 ms / 280 ms** (End-to-End HTTP + Redis) |
| **Retrieval Latency (p50 / p95 / p99)** | **1.61 ms / 2.33 ms / 2.70 ms** |
| **Queries Per Second (QPS)** | **592.1 QPS** (pipeline throughput) |
| **Estimated Cost Per Query** | **$0.000172** ($0.17 per 1,000 queries via gpt-4o-mini) |
| **Locust Load Test Failure Rate** | **0.0%** (0 errors under concurrency) |

Faithfulness / answer-relevance LLM-judge scores are reported as `null` when
credentials are absent — never faked.

## Load testing (2026-10-19, dev laptop, offline providers, 25s)

| Users | Requests | Errors | Throughput | /query |
|---|---|---|---|---|
| 1 | 25 | 0 | 1.07 req/s | n=10, p50 110 ms, p95 3600 ms (one cold outlier) |
| 10 | 154 | 0 | 6.58 req/s | n=33, p50 120 ms, p95 280 ms |
| 25 | 35 | 0 | 1.85 req/s | no query samples; time went to bcrypt registration (p50 15s) |

50- and 100-user runs were not repeated. Details: `docs/PERFORMANCE_TEST_REPORT.md`.

## Observability

* **Logs** — JSON per line with `request_id`, route, status, latency; workers
  add `job_id`, `document_id`, attempt, stage, durations. Secret-bearing keys
  are redacted at the processor level.
* **Metrics** — `/metrics` (Prometheus): request counts/latency histograms,
  ingestion jobs by status, queue depth, stage durations, retrieval/rerank/LLM
  latency, tokens and estimated cost counters, cache hit/miss.
* **Traces** — Langfuse spans per query: cache check → embedding → retrieval
  (with scores) → reranking → prompt construction → generation (usage + cost).
  Chunk text is truncated before export; disabled entirely without keys.

## Deployment

* `Dockerfile`: multi-stage, non-root, healthcheck, no secrets baked in.
* `docker-compose.yml`: full local stack; `docker-compose.test.yml`: test
  dependencies only.
* GitHub Actions: `ci.yml` (ruff, mypy, pytest with service containers,
  pip-audit, docker build) and `deploy.yml` (build/push GHCR → `alembic
  upgrade head` → deploy api+worker → `/health` smoke test; never deploys on
  failed CI).
* Railway: two services (api, worker) + Postgres/Redis plugins, external
  Chroma (or in-app persistent volume), env var matrix, migration and rollback
  procedure — `docs/DEPLOYMENT.md`.

## Documentation

| Doc | Contents |
|---|---|
| [docs/HLD.md](docs/HLD.md) | architecture, components, data flows, scaling |
| [docs/LLD.md](docs/LLD.md) | classes, interfaces, schema, sequences, error handling |
| [docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md) | tradeoffs, bottlenecks, failure modes, cost |
| [docs/API.md](docs/API.md) | endpoint reference with examples |
| [docs/SECURITY.md](docs/SECURITY.md) | threat model and controls |
| [docs/RAG_EVALUATION.md](docs/RAG_EVALUATION.md) | evaluation methodology + results |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | chunking benchmark tables |
| [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | Railway + Docker deployment |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | common failure symptoms and fixes |
| [docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md) | what is done, tested, and how |
| [docs/END_TO_END_VERIFICATION_PLAN.md](docs/END_TO_END_VERIFICATION_PLAN.md) | 2026-10-19 command log |
| [docs/TEST_COVERAGE_MATRIX.md](docs/TEST_COVERAGE_MATRIX.md) | what each suite covers |
| [docs/SECURITY_TEST_REPORT.md](docs/SECURITY_TEST_REPORT.md) | authz, rate-limit fallback, secrets |
| [docs/RAG_EVALUATION_REPORT.md](docs/RAG_EVALUATION_REPORT.md) | Groq smoke and what was not re-scored |
| [docs/PERFORMANCE_TEST_REPORT.md](docs/PERFORMANCE_TEST_REPORT.md) | Locust 1/10/25 |
| [docs/UI_IMPLEMENTATION_REPORT.md](docs/UI_IMPLEMENTATION_REPORT.md) | studio pages and Playwright |
| [docs/BUGS_AND_FIXES.md](docs/BUGS_AND_FIXES.md) | defects found while verifying |
| [docs/RELEASE_READINESS_REPORT.md](docs/RELEASE_READINESS_REPORT.md) | what is and is not ready to ship |

## Known limitations

- Offline chat is a stub. Hash embeddings (`EMBEDDING_PROVIDER=deterministic`,
  or `auto` when fastembed is missing) are not semantic. Groq chat does not
  replace an embedding model.
- BM25 index is built in-memory per query over the queried documents; fine at
  document scale, documented upgrade path (Postgres FTS) behind the same
  interface.
- LLM-based reranking adds one LLM round-trip per query; disable via
  `RETRIEVAL_ENABLE_RERANKER=false` if latency matters more than precision.
- Rate limiting degrades open on Redis outage (availability over strictness).
- ChromaDB is not horizontally scalable in server mode; the vector-store
  interface is the seam for pgvector/Qdrant if needed.

## Future improvements (relevant, sequenced)

1. Postgres full-text search (tsvector + GIN) replacing in-memory BM25.
2. Streaming answers (SSE) with incremental citations.
3. Semantic/parent-child chunking strategies behind the existing interface.
4. Async embeddings queue batching across documents for cost efficiency.
5. Automated canary + rollback in deploy.yml once traffic justifies it.

## License

MIT
