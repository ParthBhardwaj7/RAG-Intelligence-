# API Reference

Base URL (local): `http://localhost:8000`

Interactive OpenAPI docs: `http://localhost:8000/docs` (disabled in production).

All responses are JSON. Errors use a stable envelope:

```json
{
  "error": {
    "code": "not_found",
    "message": "Document not found",
    "details": {}
  }
}
```

Every response carries an `X-Request-ID` header (echoed if a well-formed one was sent).

## Authentication

The API uses bearer tokens (JWT HS256, 24 h default expiry).

| Endpoint | Method | Description | Body | Errors |
|---|---|---|---|---|
| `/api/v1/auth/register` | POST | Create an account | `{"email", "password"}` (password ≥ 10 chars) | 409 exists · 422 invalid |
| `/api/v1/auth/login` | POST | Obtain a token | `{"email", "password"}` | 401 bad credentials |

```bash
curl -X POST http://localhost:8000/api/v1/auth/register \
  -H 'Content-Type: application/json' \
  -d '{"email":"alice@example.com","password":"correct-horse-42"}'

curl -X POST http://localhost:8000/api/v1/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"email":"alice@example.com","password":"correct-horse-42"}'
# -> {"access_token":"eyJ...","token_type":"bearer"}
```

Send the token on all protected calls: `Authorization: Bearer <token>`.

Unknown email and wrong password return the same error (no account enumeration).

## Documents

| Endpoint | Method | Description | Errors |
|---|---|---|---|
| `/api/v1/documents` | POST | Upload a PDF, enqueue async ingestion | 409 duplicate · 413 too large · 415 invalid file · 429 rate limited |
| `/api/v1/documents` | GET | List your documents (`status`, `limit` ≤ 200, `offset`) | 422 bad filter |
| `/api/v1/documents/{document_id}` | GET | Document metadata | 404 |
| `/api/v1/documents/{document_id}/status` | GET | Ingestion status + latest job | 404 |
| `/api/v1/documents/{document_id}` | DELETE | Delete document, chunks, and vectors | 404 |

### Upload

`multipart/form-data` with a `file` part. PDF only; magic bytes and MIME type
are both validated; configurable size limit (`INGEST_MAX_FILE_SIZE_BYTES`, 50 MB
default). The response is **202 Accepted** — processing is asynchronous.

```bash
curl -X POST http://localhost:8000/api/v1/documents \
  -H "Authorization: Bearer $TOKEN" \
  -F file=@annual_report.pdf
```

```json
{"document_id": "doc_64815f7a33294e948ed954c4d33b825d",
 "job_id": "job_30b50d7387c5426a838cb8280e59252e",
 "status": "UPLOADED"}
```

Duplicate uploads of the same bytes for the same user return **409** with the
existing `document_id` in `details`.

### Status

```json
{
  "document_id": "doc_...",
  "status": "READY",
  "page_count": 3,
  "chunk_count": 21,
  "error_message": null,
  "job": {"job_id": "job_...", "status": "COMPLETED", "attempts": 1, "error_message": null}
}
```

Document status machine: `UPLOADED → PROCESSING → CHUNKING → EMBEDDING →
INDEXING → READY`, with `FAILED` (terminal user-visible failure) and `RETRYING`
on the retry path. Jobs additionally report `DEAD` after exhausting attempts.

## Query

`POST /api/v1/query` — grounded answer over the authenticated user's documents.

```json
{
  "query": "What was the company's revenue in 2025?",
  "document_ids": ["doc_64815f..."],
  "top_k": 10,
  "strategy": "hybrid",
  "rerank": true
}
```

* `document_ids` optional — omit to search all your READY documents.
* `top_k` 1–50 (default 10).
* `strategy` optional: `dense`, `keyword`, or `hybrid`. Omitted uses `RETRIEVAL_STRATEGY`.
* `rerank` optional. Omitted uses `RETRIEVAL_ENABLE_RERANKER`.
* Rate limit: `RATELIMIT_QUERY_REQUESTS_PER_MINUTE` (default 30/min per user).

Response:

```json
{
  "answer": "Total revenue was 4.2 billion dollars, up 12 percent [1].",
  "sources": [
    {
      "document_id": "doc_64815f...",
      "filename": "aurora.pdf",
      "page": 3,
      "chunk_id": "chk_9f2c...",
      "score": 0.8143,
      "snippet": "Financial Highlights. In fiscal year 2025 the company reported..."
    }
  ],
  "metadata": {
    "latency_ms": 412.7,
    "retrieval_ms": 38.2,
    "rerank_ms": 105.1,
    "retrieval_count": 10,
    "reranked_count": 5,
    "model": "gpt-4o-mini",
    "input_tokens": 1834,
    "output_tokens": 96,
    "estimated_cost_usd": 0.00033,
    "cache_hit": false,
    "trace_id": "b7ad6b7169203331"
  }
}
```

When retrieval produces no context blocks the answer is exactly *"I don't have
enough information in the provided documents to answer this."* and `sources` is
empty. The same sentence is in the system prompt, so a model can also abstain
while `sources` still lists the chunks that were retrieved. The system does not
guess a fact that is not in those chunks.

`POST /api/v1/query/inspect` runs the same retrieval path and returns
`metadata` plus `stages` (`dense`, `keyword`, `fused` when the strategy is
hybrid). It does not call the chat model, does not write the query cache, and
does not persist a query row.

Citations (`[n]` markers in the answer) always reference blocks that were
actually sent to the model; out-of-range markers are stripped before the
response is returned.

## Health & operations

| Endpoint | Description |
|---|---|
| `GET /health` | Liveness: always cheap, no dependency checks |
| `GET /ready` | Readiness: probes Postgres, Redis, ChromaDB, and object storage. Also reports worker heartbeat, queue depth, whether Langfuse keys are set, and the storage backend. A missing worker does not flip `status` to `degraded`. |
| `GET /metrics` | Prometheus metrics (not in OpenAPI schema) |

`/ready` returns `status: "degraded"` with per-dependency booleans when any
dependency check fails — the service stays up and reports honestly. Queue depth
is consumer-group lag plus pending plus the retry sorted set, not the raw stream length.

## Rate limits

Fixed-window counters per user (per IP before authentication), stored in Redis.
`429 Too Many Requests` responses include the domain error code
`rate_limit_exceeded`. Default limits:

| Route | Limit (per minute) |
|---|---|
| Any authenticated request | 120 |
| `POST /query` | 30 |
| `POST /documents` | 20 |

A 2× burst multiplier absorbs short spikes (configurable via
`RATELIMIT_BURST_MULTIPLIER`). If Redis raises, the process uses an in-memory
window for that call. The fallback is per process and is capped at 100,000 keys.
A Redis outage does not fail the request on its own.

## Studio

All of these require `Authorization: Bearer <token>` and are scoped to that user
except the read-only settings and evaluation report files, which contain no
secrets and no other tenant's documents.

| Endpoint | Method | Description |
|---|---|---|
| `/api/v1/studio/summary` | GET | Document counts by status, recent documents, and stats over the latest 200 queries |
| `/api/v1/documents/{document_id}/chunks` | GET | Chunks for an owned document (`limit` ≤ 200, `offset`) |
| `/api/v1/documents/{document_id}/jobs` | GET | Ingestion jobs for an owned document |
| `/api/v1/activity/queries` | GET | Recent queries (`limit` ≤ 200, `offset`) |
| `/api/v1/activity/queries/{query_id}` | GET | One owned query |
| `/api/v1/usage` | GET | Token and estimated-cost totals. `actual_provider_spend_usd` is `0.0` in offline mode and `null` otherwise (the API does not read a provider invoice) |
| `/api/v1/settings` | GET | Provider, model, embedding identity, retrieval settings. No API keys. `mutable` is false |
| `/api/v1/evaluation/reports` | GET | Names of JSON files under `evaluation/reports` |
| `/api/v1/evaluation/reports/{name}` | GET | One report. Paths outside that directory are 404 |
| `/api/v1/evaluation/runs` | POST | `{"mode":"offline"}` or `{"mode":"live"}`. `live` returns 422 when the chat model is `fake-llm` |

Chat provider selection is `LLM_PROVIDER=auto|groq|openai|offline`. `auto` uses
Groq when `GROQ_API_KEY` is set, otherwise OpenAI, otherwise the fake LLM.
Embedding selection is independent: `EMBEDDING_PROVIDER=auto|local|openai|deterministic`.
`auto` uses fastembed when the `local` extra is installed and otherwise
deterministic hash embeddings. Groq does not provide embeddings.
