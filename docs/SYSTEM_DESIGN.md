# System Design

## 1. Tradeoff log (decisions and their costs)

| Decision | Alternative rejected | Why | Cost accepted |
|---|---|---|---|
| Modular monolith + worker | Microservices | One deployable, one failure domain to reason about; ingestion is naturally batch | Worker and API share codebase versioning |
| Redis Streams for jobs | RabbitMQ/Kafka, Celery | Consumer groups + XAUTOCLAIM give at-least-once + crash recovery with zero extra infrastructure | Custom retry-zset logic; at-least-once requires idempotent stages (we have them) |
| Chroma per-tenant collections | Single collection + metadata filter | Structural tenant isolation: a filter bug cannot leak data | Collection proliferation; per-tenant HNSW graphs are small at document scale |
| Own provider interfaces (LLM/embeddings) | LangChain | Thin seams where tests need them; no framework lock-in; smaller dependency surface | We re-implemented batching/retry ourselves (small, tested) |
| In-memory BM25 per query | Postgres FTS / OpenSearch | Zero extra infra; document-scoped corpora are small (10³–10⁴ chunks) | Re-scans chunks per query; documented upgrade path behind the same `Retriever` interface |
| Deterministic offline providers | Mocking HTTP everywhere | Whole pipeline (incl. e2e) testable without credentials; deterministic eval | Not semantic; loudly logged, clearly labelled, never used silently |
| bcrypt cost 12 | Cost 10 | 2024-era password hashing margin | ~250 ms CPU per hash — measurable at load (see Bottlenecks) |
| Fixed-window rate limiting | Token bucket | Simple, atomic (INCR+EXPIRE), good enough per-route | Boundary bursts; burst multiplier absorbs |
| 202 with DB-first, storage-second | Presigned direct uploads | Simple, consistent validation + hashing server-side | Blob passes through API; large-scale would move to presigned uploads |
| LLM reranking | Cross-encoder model serving | No model hosting; reuses provider abstraction | One extra LLM round-trip (~100–500 ms) |

## 2. Bottlenecks (evidence from the load tests)

Measured on a dev laptop, single-process API, offline providers:

| Users | RPS | /query p50 | Notes |
|---|---|---|---|
| 10 | 8.1 | 72 ms | comfortable; 0 errors |
| 50 | 7.0 | 2.7 s | CPU saturation; 0 errors but latencies collapse |

Diagnosis: at 50 virtual users the single Uvicorn process is CPU-bound. The
biggest CPU consumers, in order: (1) bcrypt-12 during the registration burst,
(2) JSON serialisation + logging volume, (3) hash-based embedding math
(replaced by an API call in production).

Scaling levers, in the order they'd be applied:

1. Run multiple Uvicorn workers (`--workers N`) — the app is stateless.
2. Move bcrypt off the request path (argon2id tuned, or async hashing) if
   registration/login becomes hot.
3. Scale workers horizontally for ingestion; Redis Streams already supports
   competing consumers.
4. Tune rate limits per deployment; Redis INCR is O(1) and not the bottleneck.
5. Chroma: at multi-GB index scale, swap in a dedicated vector database behind
   the existing interface.

## 3. Failure modes

| Failure | Detection | Response | Retry | User-visible | Recovery |
|---|---|---|---|---|---|
| OpenAI unavailable | APIStatusError/timeout in provider | tenacity backoff (4 attempts) then job `RETRYING` | job backoff | ingestion: doc stays PROCESSING→RETRYING; query: 502 `llm_error` | automatic once API returns |
| OpenAI rate limited (429) | provider status | exponential backoff with jitter | yes | eventual success; query latency up | automatic |
| Redis down (API path) | connection errors | rate limiting → in-memory fallback; cache → bypass; enqueue → 503 `queue_unavailable` | client | uploads fail fast with clear code | restart Redis; nothing to reconcile |
| Redis down (worker) | claim failures logged | worker ticks retry; no data loss (DB owns state) | yes | ingestion paused | resumes automatically |
| Postgres down | `/ready` postgres=false; API 500s on writes | fail closed; no silent degradation | client | 500/503 | migrations safe (transactional DDL) |
| Chroma down | `/ready` chroma=false; vector ops raise | ingestion retries at INDEXING; queries 502 `vector_store_error` | job retry | queries fail honestly | upserts are idempotent; state consistent |
| Object storage down | download/upload errors | job retry at DOWNLOAD; upload rolls back DB row | yes | upload 502 | automatic |
| Worker crash mid-job | message idle > `claim_idle_ms` | another worker XAUTOCLAIMs | yes | none (document stuck briefly) | idempotent stages make redelivery safe |
| Corrupt/encrypted PDF | parser exceptions | `FAILED` immediately (permanent error class) | no | status=FAILED + error message | user re-uploads correct file |
| Enormous PDF | page count/size limits | rejected at upload or parse | no | 415 with limit in message | — |
| Duplicate upload | content hash lookup | 409 with existing document id | no | clear 409 | — |
| Invalid auth | JWT decode failure | 401 stable envelope | no | 401 | re-login |
| Unauthorized access | ownership check | 404 (indistinguishable from missing) | no | 404 | — |
| LLM timeout | APITimeoutError | tenacity retry → job retry | yes | query 502 `llm_timeout` | automatic |

## 4. Security design

* **AuthN/Z**: JWT HS256 (exp/nbf/type enforced), bcrypt, same-error login,
  ownership check in every repository call, 404-not-403 for foreign resources.
* **Uploads**: extension + MIME + magic bytes + size + page count; filename
  sanitisation (path traversal impossible); storage keys contain user + document
  UUIDs; local storage re-validates resolved paths.
* **Content as untrusted**: injection-scored at parse time (flagged pages
  logged), delimiters sanitised inside chunk text, hardened system prompt,
  citation validation strips phantom markers.
* **Tenant isolation**: DB scoping + per-user vector collections + user-scoped
  cache keys (three independent layers).
* **Ops security**: secrets only via env; structlog redaction filter; no stack
  traces in responses; security headers; request-size cap; CORS allow-list;
  pip-audit in CI.

## 5. Observability

Request-scoped `request_id` binds API logs; worker logs carry job/document/
stage. Prometheus covers the RED metrics + domain metrics (queue depth, stage
durations, token/cost counters, cache hit rate). Langfuse traces each query
pipeline with retrieval scores and usage; content is truncated, tracing is
off without credentials. `/ready` exposes per-dependency health.

## 6. Cost model

* **Embeddings**: `text-embedding-3-small` $0.02/1M tokens. A 10-page document
  ≈ 2.3k tokens ≈ $0.00005. Content-hash dedupe + Redis embedding cache mean
  re-ingesting identical chunks costs nothing.
* **Generation**: `gpt-4o-mini` $0.15/$0.60 per 1M tokens. A grounded answer
  with 5 context blocks ≈ 1.8k in / 100 out ≈ $0.0003.
* **Reranking** adds ≈ 120 tokens out per query when enabled.
* Query caching (15 min TTL) removes repeated identical questions entirely.
* Cost counters (`estimated_cost_usd_total`) plus per-query `estimated_cost`
  give live spend visibility; price tables are configuration, not code.

## 7. Scaling strategy summary

Stateless API (scale out) → competing consumers on the queue (scale out) →
Postgres (pooling; read replicas when read-heavy) → Chroma (per-tenant
collections; swap to pgvector/Qdrant behind the interface at scale) →
object storage (S3 is effectively infinite). The design deliberately keeps
every stateful dependency behind an interface so each can be replaced
independently when evidence demands it.
