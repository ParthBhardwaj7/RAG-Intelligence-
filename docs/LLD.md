# Low-Level Design (LLD)

## 1. Package layout

```text
app/
├── main.py                    # app factory, middleware wiring, error handlers
├── api/
│   ├── deps.py                # ServiceContainer + build_container (composition root)
│   ├── dependencies.py        # FastAPI deps: auth, session, rate limiting
│   └── v1/{auth,documents,query,health,router}.py
├── core/
│   ├── config.py              # nested pydantic-settings groups
│   ├── security.py            # bcrypt, JWT, hashing, filename/injection guards
│   ├── logging.py             # structlog JSON config + secret redaction
│   ├── exceptions.py          # AppError hierarchy with stable codes
│   └── middleware.py          # request-id, body limit, access log, 500 guard
├── domain/
│   ├── ingestion/{pdf_parser.py, chunking/{base,fixed_size,recursive,factory}.py}
│   ├── retrieval/{base,dense,keyword,hybrid}.py, rerankers/{base,llm_reranker,noop}.py
│   └── query/{prompts,context(prompts),citations,pipeline}.py
├── application/
│   ├── document_service.py    # upload validation + lifecycle + deletion
│   ├── ingestion_service.py   # the ingestion pipeline (worker's core)
│   ├── query_service.py       # authorization + pipeline + query recording
│   └── auth_service.py        # register/login
├── infrastructure/
│   ├── database/{base,models,session}.py, repositories/{user,document,ingestion_job,chunk,query}_repository.py
│   ├── vectorstore/{base,chroma_store}.py
│   ├── storage/{base,local_storage,s3_storage,factory}.py
│   ├── embeddings/{base,openai_provider,deterministic_provider,factory}.py
│   ├── llm/{base,openai_provider,fake_provider,factory}.py
│   ├── queue/{base,redis_stream_queue}.py
│   ├── cache/{query_cache,embedding_cache}.py
│   ├── observability/{metrics,tracing}.py
│   └── ratelimit.py
├── workers/{ingestion_worker.py, run_worker.py}
└── schemas/{common,auth,documents,query}.py
```

## 2. Interfaces (all external effects are behind these)

```python
class ObjectStorage:            # upload/download/delete/exists/health_check
class VectorStore:              # add_documents/similarity_search/delete_document/count/health_check
    # namespace parameter = tenant boundary (user uuid hex)
class EmbeddingProvider:        # embed_documents(texts) -> EmbeddingResult, embed_query
class LLMProvider:              # generate(messages, temperature, max_tokens) -> LLMResult
class ChunkingStrategy:         # chunk(document_id, [(page, text)]) -> [ChunkData]
class Retriever:                # retrieve(RetrievalRequest) -> [RetrievedChunk]
class Reranker:                 # rerank(query, chunks, top_n) -> [RetrievedChunk]
class JobQueue:                 # ensure_group/enqueue/enqueue_at/claim/reclaim_stale/ack/depth
```

Provider implementations: `OpenAI*`, `Deterministic*`/`Fake*` (offline),
`LocalFileStorage`/`S3Storage`, `ChromaVectorStore`, `RedisStreamQueue`,
`LLMReranker`/`NoopReranker`, `DenseRetriever`/`KeywordRetriever`/`HybridRetriever`.

## 3. Database schema

| Table | Key columns | Notes |
|---|---|---|
| `users` | id UUID pk, email unique, password_hash, timestamps | bcrypt digest only |
| `documents` | id UUID pk, user_id FK, filename, storage_key unique, content_hash, file_size, page_count, status enum, chunk_count, error_message | partial-unique `(user_id, content_hash)` for non-DELETED rows |
| `ingestion_jobs` | id UUID pk, document_id FK, status enum, attempts, max_attempts, stage_timings JSON, timestamps | history per document |
| `chunks` | id UUID pk, document_id FK, page_number, chunk_index, content_hash, content, vector_id, metadata JSON | unique `(document_id, chunk_index)`; `vector_id` joins to Chroma |
| `queries` | id UUID pk, user_id FK, query_text, answer, latency_ms, tokens, estimated_cost, model, cache_hit, trace_id | audit/analytics |
| `blob_backup` | key, content bytes | test-only storage fallback |

UUIDs (`sa.Uuid`) + JSON + timezone-aware datetimes keep models portable
between PostgreSQL and SQLite (tests). All access goes through repositories —
routes never write queries.

## 4. Key algorithms

### Recursive chunking (`domain/ingestion/chunking/recursive.py`)
Paragraph → sentence → word splitting with a character budget; overlap carried
from the previous piece's tail; hard word-boundary split for oversized
sentences; chunks never span pages (citations stay page-exact).

### Hybrid retrieval + RRF (`domain/retrieval/hybrid.py`)
Both legs fetch `max(top_k, rerank_candidate_count)` candidates concurrently;
weighted RRF scores each chunk by `Σ weight_i / (k + rank_i)`; keyword-leg
failure degrades to dense-only (never fails the query).

### Citation validation (`domain/query/citations.py`)
Extract `[n]` markers → map to the exact context blocks sent to the model →
drop out-of-range markers → sources in first-mention order. No context-cited
answers fall back to exposing the actual context chunks (provenance always
exists). `strip_unresolved_markers` guarantees users never see a citation that
points nowhere.

### Queue semantics (`infrastructure/queue/redis_stream_queue.py`)
`XADD` enqueue → `XREADGROUP` claim → `XACK` on completion; `XAUTOCLAIM`
reclaims idle-pending messages (dead consumers); retries scheduled in a zset,
atomically moved back by `ZREM`+`XADD` in `poll_due`.

## 5. Sequence flows

### Upload → READY

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API
    participant DB as PostgreSQL
    participant S as Storage
    participant Q as Redis Stream
    participant W as Worker
    participant E as Embeddings
    participant V as ChromaDB
    C->>A: POST /documents (PDF)
    A->>A: validate mime/size/magic, sha256
    A->>DB: insert document(UPLOADED) + job(PENDING)
    A->>S: upload blob
    A->>Q: XADD job
    A-->>C: 202 {document_id, job_id}
    W->>Q: XREADGROUP claim
    W->>S: download PDF
    W->>DB: status PROCESSING
    W->>W: parse (PyMuPDF) -> chunk -> ids/hash
    W->>DB: replace chunks (idempotent), status CHUNKING->EMBEDDING
    W->>E: embed unique content hashes (Redis-cached)
    W->>V: delete document vectors, upsert with deterministic ids
    W->>DB: status READY
    W->>Q: XACK
```

### Failure & retry

```mermaid
sequenceDiagram
    participant W as Worker
    participant DB as PostgreSQL
    participant Q as Queue
    W->>W: stage raises (e.g. vector store down)
    W->>DB: document FAILED, job RETRYING (attempt N)
    W->>Q: ZADD retry@now+backoff; XACK original
    Note over W,Q: backoff = base * 2^(N-1)
    W->>Q: poll_due moves job back to stream
    W->>W: reprocess (idempotent: chunks replaced, vectors upserted)
    alt attempts exhausted
        W->>DB: job DEAD, document FAILED (terminal)
    end
```

### Authentication

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API
    participant DB as PostgreSQL
    C->>A: POST /auth/login {email, password}
    A->>DB: SELECT user by email
    A->>A: bcrypt.checkpw (same error if user missing)
    A-->>C: {access_token} (HS256, sub=user_<hex>, exp)
    C->>A: Authorization: Bearer <jwt>
    A->>A: decode + require(sub, exp, type=access)
    A->>DB: load user (must be active)
```

### Cache hit / miss

```mermaid
sequenceDiagram
    participant A as API
    participant R as Redis
    participant P as RAG pipeline
    A->>A: key = sha256(version, user, model, config, doc_ids, doc_hashes, query)
    A->>R: GET key
    alt hit
        R-->>A: {answer, sources, metadata}
        Note over A: metadata.cache_hit=true
    else miss
        A->>P: full pipeline
        P-->>A: response
        A->>R: SETEX key ttl=900
    end
```

## 6. Error handling matrix

| Error | HTTP | Raised by | Retry? |
|---|---|---|---|
| `validation_error` | 422 | schema validation | no |
| `authentication_failed` | 401 | missing/expired/invalid JWT | no |
| `not_found` | 404 | missing **or foreign** document | no |
| `already_exists` | 409 | duplicate content hash | no |
| `invalid_file` | 415 | mime/magic/size/empty | no |
| `payload_too_large` | 413 | request body limit middleware | no |
| `rate_limit_exceeded` | 429 | fixed-window limiter | after window |
| `pdf_encrypted` / `pdf_parse_failed` / `unsupported_document` | 415/500 mapped via job | parser | **permanent** (no retry) |
| `storage_error` / `vector_store_error` / `embedding_error` | 502 via job | adapters | yes (backoff) |
| `llm_timeout` / `llm_error` | 502 | LLM provider | transport-level retry (tenacity) then job retry |
| `queue_unavailable` | 503 | Redis outages on enqueue | client may retry |
| `internal_error` | 500 | unhandled | no (alert) |

Unhandled exceptions never leak stack traces: middleware converts them to a
generic 500 envelope and logs server-side.
