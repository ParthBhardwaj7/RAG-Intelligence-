# End-to-end verification record

Recorded 2026-10-19 from commands run in this workspace. This is the evidence log, not a forecast.

## What was verified

| Check | Command / setup | Result |
|---|---|---|
| Full pytest (offline providers forced in `tests/conftest.py`) | `.\.venv\Scripts\python.exe -m pytest -q --tb=line` against `docker-compose.test.yml` (Postgres `5433`, Redis `6380`, Chroma `8002`) | 140 passed, exit 0. An earlier run took about 175s. The run after the keyword, Groq-model, and Langfuse fixes took about 96s and also passed 140. |
| Follow-up unit tests | `pytest tests/unit/test_providers.py tests/unit/test_rag_pipeline.py -q --tb=line` | 11 passed |
| Ruff | `ruff check` on the follow-up files, and earlier `ruff check app tests` | Clean on the files checked |
| Mypy | `mypy app` earlier (97 files); follow-up `mypy` on `tracing.py`, `keyword.py`, `config.py` | Clean |
| Frontend typecheck and build | `npm run lint` (`tsc -b`) and `npm run build` in `web/` | Succeeded. Built assets were produced under `web/dist` (gitignored). |
| Playwright | `npx playwright test` with `baseURL` `http://127.0.0.1:3010`, `reuseExistingServer: false` | 6 passed in about 1.1 min (desktop and mobile) |
| Locust offline | Locust 2.46.6, host `http://127.0.0.1:8000`, 25s, `LLM_PROVIDER=offline`, `EMBEDDING_PROVIDER=deterministic` | 1, 10, and 25 users. Zero HTTP failures. Details in `docs/PERFORMANCE_TEST_REPORT.md`. |
| Worker stop / restart | Offline API on port 8000, stream `studio:ingestion:jobs` | Upload while the worker was stopped stayed `UPLOADED`. After restart the same document moved through `INDEXING` to `READY`. Document `doc_fab1de5c346c4f2786ada34013005fe2`. |
| Redis-down rate limit | `RateLimiter` pointed at `redis://127.0.0.1:6399/0` (nothing listening), limit 2/min, burst multiplier 1 | Redis `TimeoutError`, then in-memory fallback. Tenant A: allow, allow, deny, deny. Tenant B's first call allowed. Single process only. |
| Live Groq + Langfuse | `.\.venv\Scripts\python.exe -m scripts.live_provider_check` with `LLM_PROVIDER=auto`, `EMBEDDING_PROVIDER=deterministic`, `GROQ_CHAT_MODEL=openai/gpt-oss-20b`, `LANGFUSE_ENABLED=true`, stream `live:ingestion:jobs` | Passed. See below. |

## Live provider pass (2026-10-19 19:13 local)

Process environment was set explicitly so a leftover `LLM_PROVIDER=offline` could not hide the Groq call. Secrets stayed in gitignored `.env` and were not printed.

| Field | Observed |
|---|---|
| Resolved chat model | `openai/gpt-oss-20b` (provider Groq) |
| Embedding model | `deterministic-hash-256` |
| Langfuse configured | true |
| Document status | `READY` (1 page, 1 chunk) |
| Grounded question | "What revenue figure does the document mention?" |
| Grounded answer | Cited Aurora Dynamics total revenue of 4.2 billion dollars in fiscal year 2025, with marker `[1]` |
| Grounded sources | 1 |
| Grounded cache | false |
| Estimated cost | `8.2e-05` USD (price table estimate, not an invoice) |
| Trace id | `3ec7b6de1118e321ac8b123d66540560` |
| Repeated question | `cache_hit` true (no second `rag_pipeline_complete` log) |
| Unsupported question | "What is the company's patent number for a fusion reactor?" |
| Unsupported answer | `I don't have enough information in the provided documents to answer this.` |
| Unsupported sources | 1 chunk was still retrieved; the model abstained. This is not the empty-retrieval path. |

An earlier call with `llama-3.3-70b-versatile` returned Groq `404 model_not_found`. The account's model list did not include that id. The default in config and `.env.example` is now `openai/gpt-oss-20b`.

## What was not verified

- `fastembed` is declared as the optional extra `local` and is not installed in `.venv`. `EMBEDDING_PROVIDER=auto` falls back to deterministic hash embeddings when the import fails. Semantic dense quality was not measured.
- Docker image was not rebuilt after the UI stage was added to the Dockerfile.
- GitHub Actions was edited (`frontend` and `playwright` jobs) and was not executed on GitHub.
- Locust was not run at 50 or 100 users.
- No OpenAI key and no S3 backend were configured. Storage for this pass was local.
- Playwright did not save screenshots of the successful pages (`screenshot` is `only-on-failure`).
- `npm audit` reported 7 vulnerabilities (2 moderate, 5 high). They were not force-fixed.

## Post-fix full suite

After the keyword retrieval fix, the `openai/gpt-oss-20b` default, Langfuse `.env` loading, and the `start_as_current_observation` tracer change:

`.\.venv\Scripts\python.exe -m pytest -q --tb=line` — 140 passed, exit 0, about 96s.
