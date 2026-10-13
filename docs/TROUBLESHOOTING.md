# Troubleshooting

Symptom-first guide. Check `/ready` first — it names the unhealthy dependency.

## Startup

**API crashes at boot with `Could not connect to a Chroma server`**
Chroma's client connects eagerly in some paths; the store is configured
`CHROMA_MODE=http` but the server is unreachable. Start the chroma container
(`docker compose up -d chroma`) or set `CHROMA_MODE=local` for single-process
development. The API normally boots degraded and reports `chroma: false` on
`/ready` — this error means Chroma was touched during import-time wiring.

**`AUTH_JWT_SECRET must be at least 16 characters`**
Config validation. Set a real secret (`openssl rand -hex 32`).

**`sqlalchemy.exc.OperationalError: could not connect to server`**
Postgres down or wrong `DB_URL`. Verify `docker compose ps postgres` and that
the URL scheme is `postgresql+asyncpg://`.

## Ingestion

**Document stuck in `UPLOADED` / `PROCESSING`**
1. Is the worker running? (`docker compose ps worker`,
   `python -m app.workers.run_worker` locally.)
2. Queue depth metric `ingestion_queue_depth` > 0 with a running worker means
   the worker is failing per-message — check worker logs for
   `job_dead` / `ingestion_stage_failed` with the stage name.
3. Redis flushed while a job was pending? Jobs live only in the stream —
   re-upload or enqueue manually; Postgres rows are safe.

**`status: FAILED` with `pdf_parse_failed` / `pdf_encrypted`**
Permanent parse failures (corrupt or password-protected PDF). Not retried.
Re-export a clean PDF; encrypted PDFs are rejected by policy.

**`status: FAILED` with `storage_error` / `vector_store_error`**
Transient dependency failure. The job retries with backoff; if it reaches
`DEAD` (attempts exhausted), re-upload the document — all pipeline stages are
idempotent, so re-ingestion is safe.

**READY but queries return "I don't have enough information…"**
* The document may genuinely not contain the answer (working as intended).
* Offline mode (no `OPENAI_API_KEY`) has lexical-only embeddings — semantic
  paraphrases may miss. Set the key.
* Check `retrieval_count` in the response metadata: 0 means the tenant's
  collection was empty (see next item).

## Queries

**404 `Document not queryable`**
The document is not `READY` yet, the id belongs to another user (404 is
intentional for foreign documents), or the id is malformed.

**502 `vector_store_error` / `llm_error` / `embedding_error`**
The corresponding dependency failed after retries. Inspect logs for the
request id; check `/ready` and provider status/quotas.

**429 `rate_limit_exceeded`**
Fixed-window limit hit for the route (query: 30/min default). Wait for the
window or raise `RATELIMIT_*` settings.

**Cached answer looks stale after changing retrieval settings**
Bump `CACHE_CACHE_VERSION` (or wait out the 15-minute TTL). Cache keys include
model, retrieval config, document ids, and each document's content hash.

## Observability

**`/metrics` is empty or default**
Prometheus client registers on import; if a custom process spawns multiple
apps in one interpreter, metrics registries collide. Run one app per process.

**Langfuse traces missing**
Tracing requires `LANGFUSE_PUBLIC_KEY` + `LANGFUSE_SECRET_KEY` (+ reachable
`LANGFUSE_HOST`). Without them the tracer is a no-op by design.

**Logs are console-coloured, not JSON**
`APP_LOG_JSON=false` (or unset) falls back to the pretty console renderer.
Set `APP_LOG_JSON=true` for structured output.

## Docker

**Container exits with permission errors writing `/app/data`**
The image runs as `appuser`; the data volume must be writable. Use the
provided named volumes (`app_data`) or `chown 1000:1000` the bind mount.

**Worker container immediately exits**
`docker compose logs worker` — most commonly a missing env var (config
validation raises at boot). Compare against `.env.example`.

## Local test suite

**Integration/e2e/security tests skip with "integration services not running"**
Start the dependency stack: `docker compose -f docker-compose.test.yml up -d
--wait` (Postgres :5433, Redis :6380, Chroma :8002).

** alembic fails with "Can't locate revision"**
The migrations directory was moved or `alembic_version` holds an unknown
revision. Inspect `SELECT * FROM alembic_version;` and align the code version
or restore the migration file.
