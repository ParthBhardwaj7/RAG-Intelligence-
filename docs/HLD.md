# High-Level Design (HLD)

## 1. Purpose

RAG Document Intelligence API is a multi-tenant Retrieval-Augmented Generation
platform: users upload PDFs, documents are processed asynchronously into
searchable chunks, and questions are answered by an LLM grounded in retrieved
document content with verifiable citations.

## 2. Architecture

```mermaid
flowchart TB
    Client[Client] -->|HTTPS| API[FastAPI API<br/>auth · validation · rate limiting]
    API --> PG[(PostgreSQL<br/>users · documents · jobs<br/>chunks · query log)]
    API --> RD[(Redis<br/>queue · cache · rate limits)]
    API --> ST[Object Storage<br/>PDF blobs]
    API --> CH[ChromaDB<br/>vectors per tenant]
    API --> LF[Langfuse<br/>traces]

    API -->|enqueue job| RD
    RD -->|consume| W[Ingestion Worker]
    W --> ST
    W --> CH
    W --> PG
    W -->|embeddings| AI[OpenAI<br/>or offline providers]

    API -->|query pipeline| CH
    API -->|retrieval + generation| AI
```

### Layering (modular monolith)

```text
api/            HTTP concerns only: routing, schemas, status codes
application/    use-cases: document upload, query, ingestion pipeline, auth
domain/         pure business logic: parsing, chunking, retrieval, prompts,
                citations — no framework imports
infrastructure/ adapters: SQLAlchemy repos, Redis queue/caches, ChromaDB,
                storage (local/S3), OpenAI providers, Langfuse, metrics
workers/        standalone process consuming the Redis Stream queue
```

Dependencies point inward only: `api → application → domain`, with
`infrastructure` implementing domain/infrastructure-agnostic interfaces.
The domain layer imports neither FastAPI nor SQLAlchemy.

## 3. Components

| Component | Responsibility | Technology |
|---|---|---|
| API service | Synchronous request handling, auth, rate limits | FastAPI, Uvicorn |
| Worker service | Async ingestion: parse → chunk → embed → index | Python process, Redis Streams |
| Metadata store | Users, documents, jobs, chunks, query audit log | PostgreSQL + SQLAlchemy + Alembic |
| Queue | At-least-once job delivery, retries, crash recovery | Redis Streams (consumer groups, XAUTOCLAIM) |
| Vector store | kNN over chunk embeddings | ChromaDB (HTTP), one collection per tenant |
| Object storage | Original PDF bytes | S3-compatible (prod) / filesystem (dev) |
| Embeddings | Query + chunk vectors | OpenAI `text-embedding-3-small` (deterministic offline fallback) |
| LLM | Answer generation + reranking | OpenAI chat models (scripted offline fallback) |
| Cache | Query answers, embedding reuse | Redis |
| Observability | Structured logs, metrics, traces | structlog JSON, Prometheus, Langfuse |

## 4. Data flow

### Ingestion (write path)

1. `POST /documents`: validate (extension, MIME, size, `%PDF-` magic) →
   SHA-256 → store metadata row `UPLOADED` → upload blob → enqueue job → `202`.
2. Worker claims the job, drives the state machine
   `PROCESSING → CHUNKING → EMBEDDING → INDEXING → READY`.
3. Chunks are written to Postgres (idempotent wipe+insert); embeddings are
   computed per unique content hash (Redis-cached, cross-document reuse);
   vectors are upserted into the tenant's Chroma collection.
4. Failures: permanent (corrupt/encrypted PDF) → `FAILED` immediately;
   transient → exponential backoff retry (`RETRYING`), `DEAD` after N attempts.

### Query (read path)

1. Authenticate → rate limit → authorize every requested document.
2. Cache lookup keyed by (user, query, model, retrieval config, doc hashes).
3. On miss: embed query → hybrid retrieval (dense kNN + BM25, RRF fusion) →
   LLM rerank to top-5 → numbered context blocks → hardened system prompt →
   generation → citation extraction/validation → cache write.

## 5. Multi-tenancy

Ownership is enforced in three independent layers:

1. **PostgreSQL**: every row scoped by `user_id` FK; repositories require the
   owner id on every read/write.
2. **Vector store**: one Chroma collection per user
   (`{prefix}_{user_uuid_hex}`) — even a buggy metadata filter cannot leak
   cross-tenant data.
3. **Cache**: query-cache keys include the user id; cached answers are never
   shared.

Missing *or* foreign documents return the same `404` (no existence leakage).

## 6. Deployment architecture

Two containers of the same image (`api`, `worker`) plus managed/containerised
PostgreSQL, Redis, ChromaDB. Railway (or any Docker host) runs migrations via
`alembic upgrade head` as a release step. See `docs/DEPLOYMENT.md`.

```text
                    ┌────────────┐   ┌────────────┐
  Internet ─TLS──▶  │  api (xN)  │   │ worker (xN)│
                    └─────┬──────┘   └─────┬──────┘
                          ▼                ▼
        PostgreSQL · Redis · ChromaDB · S3 · OpenAI · Langfuse
```

## 7. Scalability

* **API**: stateless — scale horizontally behind any load balancer.
* **Worker**: consumer-group model; add workers to scale ingestion linearly.
* **Postgres**: connection pooling; indexes on all hot paths (status, user,
  content hash, chunk lookups).
* **Chroma**: per-tenant collections keep HNSW graphs small; the store sits
  behind an interface, so a move to pgvector/Qdrant is a single adapter.
* **Embeddings**: batching + content-hash reuse cap cost during re-ingestion.

## 8. Reliability

* At-least-once queue with visibility-timeout reclamation (crashed workers
  cannot strand a job); all pipeline stages are idempotent.
* PostgreSQL is the single source of truth; Redis is disposable.
* Every external dependency degrades explicitly: `/ready` reports health,
  retrieval falls back dense→BM25 fusion tolerantly, rate limiting falls back
  to in-memory on Redis outage (documented tradeoff).
* Document-level retries with exponential backoff and terminal `DEAD` state.

## 9. Security posture (summary)

JWT auth, bcrypt password hashing, ownership checks on every operation,
Redis-backed rate limiting, strict upload validation, prompt-injection
hardening (flagging + system-prompt rules + citation validation), structured
logging with secret redaction, security headers. Full detail:
`docs/SECURITY.md`.
