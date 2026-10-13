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
    API -->|retrieve + generate| AI[OpenAI / offline providers]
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
| AI | OpenAI SDK behind own provider interfaces | swappable; offline deterministic fallback for tests |
| Observability | structlog, prometheus-client, Langfuse | JSON logs, metrics, LLM traces |
| Tests | pytest, pytest-asyncio, httpx, Locust | unit + integration + e2e + security + load |

Deliberately **not** used: LangChain (our own interfaces are thinner and the
abstraction seams land where the tests need them), Kubernetes/Kafka (no
measurable need at this scale — documented in `docs/SYSTEM_DESIGN.md`).

## Quick start

Prerequisites: Python 3.12+, Docker.

```bash
git clone <repo> && cd rag-document-intelligence
cp .env.example .env                     # optionally add OPENAI_API_KEY

docker compose up -d --build             # api + worker + postgres + redis + chroma
docker compose exec api alembic upgrade head
```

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

Without `OPENAI_API_KEY` the stack runs in a clearly-labelled offline mode
(deterministic hash embeddings + scripted LLM): the full pipeline works
end-to-end for development/CI, but answer quality and semantic retrieval need
real credentials.

## Environment

All configuration is environment-driven (`.env.example` documents every
variable): database/Redis URLs, JWT secret, storage backend (`local`/`s3`),
OpenAI models + price tables, Chroma mode, retrieval knobs (top_k, reranker,
fusion weights), ingestion limits, rate limits, cache TTL, Langfuse keys.
Secrets are never hardcoded and never logged (structlog redaction filter).

## Testing

```bash
docker compose -f docker-compose.test.yml up -d --wait   # Postgres/Redis/Chroma
pytest                                                    # everything
pytest -m unit                                            # hermetic unit tests only
```

Actual results from the final full run (see `docs/IMPLEMENTATION_STATUS.md`):

| Suite | Result |
|---|---|
| Unit | 82 passed |
| Integration (real Postgres/Redis/Chroma) | 29 passed |
| E2E (upload→ingest→query→citations→delete) | 8 passed |
| Security (authz, injection, rate limits, malicious files) | 16 passed |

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
annual report with exact page-level ground truth), a 16-question dataset, and
runners producing JSON reports:

```bash
python scripts/generate_eval_fixture.py
python -m evaluation.runners.retrieval_eval        # Recall@K, MRR, NDCG per strategy
python -m evaluation.runners.generation_eval       # citation correctness (+LLM judge with creds)
python -m evaluation.runners.chunking_benchmark    # 5 chunking configurations
```

Actual results (deterministic offline embeddings; relative comparisons valid —
`docs/BENCHMARKS.md` has the full tables):

| Strategy | Recall@5 | MRR | NDCG@5 | Avg latency |
|---|---|---|---|---|
| Dense | 0.938 | 0.705 | 0.756 | 0.6 ms |
| Keyword (BM25) | 0.938 | 0.948 | 0.938 | 2.7 ms |
| Hybrid (RRF) | 0.938 | 0.821 | 0.843 | 3.5 ms |

Faithfulness / answer-relevance LLM-judge scores are reported as `null` when
credentials are absent — never faked.

## Load testing (actual runs, dev laptop, offline providers)

| Scenario | Users | RPS | Errors | /query p50 | /query p95 |
|---|---|---|---|---|---|
| Mixed read+write | 10 | 8.1 | 0% | 72 ms | 230 ms |
| Mixed read+write | 50 | 7.0 | 0% | 2.7 s | 3.5 s |

At 50 users a single-process dev API saturates (CPU-bound: bcrypt-12 on the
registration burst, one Uvicorn worker). Findings and scaling guidance:
`docs/SYSTEM_DESIGN.md` → *Bottlenecks*.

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

## Known limitations

- Offline mode (no `OPENAI_API_KEY`) has lexical-only retrieval and stub
  answers — by design, clearly logged; production quality needs real keys.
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
