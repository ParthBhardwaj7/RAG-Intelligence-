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
  "top_k": 10
}
```

* `document_ids` optional — omit to search all your READY documents.
* `top_k` 1–50 (default 10).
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

When retrieval finds nothing relevant the answer is exactly *"I don't have
enough information in the provided documents to answer this."* with empty
sources — the system does not guess.

Citations (`[n]` markers in the answer) always reference blocks that were
actually sent to the model; out-of-range markers are stripped before the
response is returned.

## Health & operations

| Endpoint | Description |
|---|---|
| `GET /health` | Liveness: always cheap, no dependency checks |
| `GET /ready` | Readiness: probes Postgres, Redis, ChromaDB, object storage |
| `GET /metrics` | Prometheus metrics (not in OpenAPI schema) |

`/ready` returns `status: "degraded"` with per-dependency booleans when any
check fails — the service stays up and reports honestly.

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
`RATELIMIT_BURST_MULTIPLIER`).
