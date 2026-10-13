# Deployment

## Topology

| Service | Image/command | Notes |
|---|---|---|
| api | `uvicorn app.main:app` (same image) | stateless, scale horizontally |
| worker | `python -m app.workers.run_worker` | competing consumer on Redis Streams |
| PostgreSQL 16 | managed (Railway plugin / RDS) | source of truth |
| Redis 7 | managed (Railway plugin / ElastiCache) | queue + caches + rate limits |
| ChromaDB 1.x | container or external host | vector store (HTTP mode) |
| Object storage | AWS S3 / Cloudflare R2 / MinIO | PDF blobs (S3 API) |
| OpenAI / Langfuse | external SaaS | embeddings, generation, tracing |

The same image serves api and worker; the command differs. No secrets are
baked into the image — everything is environment-driven.

## Docker Compose (self-hosted)

```bash
cp .env.example .env          # fill in secrets
docker compose up -d --build
docker compose exec api alembic upgrade head   # migrations (idempotent)
```

## Railway

Railway deployment is **documented and prepared** (image, commands, migration
step, env matrix) but has **not been executed against a live Railway account**
from this environment — treat the following as the runbook.

### Services

1. Create a project; add **PostgreSQL** and **Redis** plugins.
2. Deploy two services from the repo (Railway builds the Dockerfile):
   * `api` — start command from the Dockerfile (`uvicorn app.main:app ...`),
     exposed via Railway's TCP proxy/domain.
   * `worker` — start command `python -m app.workers.run_worker`, no public
     networking.
3. Chroma: run a Chroma container in the same project (set
   `CHROMA_HOST=chroma`, `CHROMA_PORT=8000` using Railway's private networking)
   or point at an external Chroma/managed vector host.

### Environment variables (required)

```
APP_ENVIRONMENT=production
APP_PUBLIC_URL=https://<your-domain>
AUTH_JWT_SECRET=<openssl rand -hex 32>
DB_URL=postgresql+asyncpg://<user>:<pass>@<host>:<port>/<db>   # from Postgres plugin
REDIS_URL=redis://default:<pass>@<host>:<port>
CHROMA_MODE=http
CHROMA_HOST=<chroma host>
CHROMA_PORT=<chroma port>
STORAGE_BACKEND=s3
STORAGE_S3_BUCKET=<bucket>
STORAGE_S3_REGION=<region>
STORAGE_S3_ACCESS_KEY_ID=<key>
STORAGE_S3_SECRET_ACCESS_KEY=<secret>
# optional (R2/MinIO): STORAGE_S3_ENDPOINT_URL, STORAGE_S3_FORCE_PATH_STYLE=true
OPENAI_API_KEY=sk-...                      # required for production-quality answers
LANGFUSE_PUBLIC_KEY= / LANGFUSE_SECRET_KEY= / LANGFUSE_HOST=   # optional tracing
RATELIMIT_*, RETRIEVAL_*, INGEST_*         # optional tuning, see .env.example
```

### Migrations

Run `alembic upgrade head` **before** starting new API/worker versions. In the
provided `deploy.yml` this is a dedicated deploy step (`railway run --service
api -- alembic upgrade head`); alternatively configure a Railway release
command. Migrations are transactional and additive — they never destroy data.

### Health checks & deployment verification

* Railway healthcheck: `/health` (liveness) on the api service.
* Post-deploy smoke test in `deploy.yml`: poll `/health` until 200 (12 × 10 s),
  fail the deploy otherwise.
* Check `/ready` manually after first deploy: all four checks must be true.

### Rollback

1. Redeploy the previous image digest: Railway → service → Deploys → rollback,
   or `railway up` from the previous git tag. The image is also retained in
   GHCR tagged by commit SHA.
2. **Do not** run `alembic downgrade` on rollback unless the previous version
   requires it — additive migrations keep backward compatibility.
3. In-flight ingestion jobs survive rollbacks: state lives in Postgres, the
   queue redelivers, and all stages are idempotent.

## Production checklist

- [ ] `AUTH_JWT_SECRET` is a fresh 32-byte random value (never the example)
- [ ] `OPENAI_API_KEY` set (offline fallback is not production-grade)
- [ ] `STORAGE_BACKEND=s3` with real credentials
- [ ] `APP_ENVIRONMENT=production` (disables /docs, /redoc, /openapi.json)
- [ ] Chroma reachable and persistent (volume or external service)
- [ ] `/ready` all green; alert on `/metrics` (`ingestion_jobs_total{status="dead"}`)
- [ ] Redis persistence enabled (AOF) so queue state survives restarts
- [ ] Backups: Postgres automated snapshots; bucket lifecycle rules
- [ ] Log drain shipping the JSON lines (they are the audit trail)
