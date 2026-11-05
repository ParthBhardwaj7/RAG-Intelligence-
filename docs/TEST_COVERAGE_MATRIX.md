# Test coverage matrix

Date: 2026-10-19. Providers in pytest are forced to `LLM_PROVIDER=offline` and `EMBEDDING_PROVIDER=deterministic` in `tests/conftest.py` before the app is imported, so a developer `.env` cannot leak Groq into the suite.

| Area | Unit | Integration | API / e2e | Browser | Live |
|---|---|---|---|---|---|
| Groq vs OpenAI vs offline chat selection | `tests/unit/test_providers.py` | — | — | — | `scripts/live_provider_check.py` resolved `openai/gpt-oss-20b` |
| Embedding identity in cache keys and Chroma collection names | `tests/unit/test_providers.py` | — | — | — | Live run used `deterministic-hash-256` |
| Fastembed local embeddings | Import fallback only | — | — | — | Not run; package not installed |
| Hybrid retrieve / inspect stages | pipeline unit tests | — | `tests/e2e/test_studio_api.py` inspects hybrid stages | Retrieval explorer page is in the Playwright navigation set | Dense leg hit 1 chunk; keyword lazy-load bug fixed before the successful live run |
| Query cache | `tests/unit/test_rag_pipeline.py` | — | `tests/e2e/test_full_flow.py` asserts second query `cache_hit` | Ask page renders the cache flag from the API | Live repeat `cache_hit` true |
| Citations and abstention | pipeline unit tests | — | full-flow e2e | Ask page asserts the insufficient-evidence sentence | Live grounded answer had `[1]`; unsupported question returned the exact abstention sentence |
| Auth, tenant isolation, bad login | — | repository tests | studio API tenant 404; security tests | Playwright: bad login, protected route, second user cannot see the first user's file | Live script registers a fresh user per run |
| Documents, jobs, chunks, summary, usage, settings | — | — | `tests/e2e/test_studio_api.py` | Playwright upload, status `READY`, ask | Live upload reached `READY` |
| Worker heartbeat and queue depth | queue depth uses consumer-group lag + pending + retry zset, not `XLEN` | — | `/ready` includes worker and queue depth; worker down does not fail readiness | Health page reads `/ready` | Worker kill/restart observed offline |
| Rate limit | `TestRateLimiterMemory` with `redis=None` | — | security tests cover 429 | — | Closed port `6399`: timeout, then per-key memory limit |
| Evaluation reports path traversal | — | — | report route uses `Path.is_relative_to` | Evaluation lab lists files the API returns | Not a live-model eval rerun |
| SPA serving | — | — | catch-all skips `api`, `health`, `ready`, `metrics`, `docs` | Playwright against Vite on port 3010 | Docker image that copies `web/dist` was not built this session |

## Counts from this session

- Full pytest after the follow-up fixes: 140 passed, exit 0, about 96s.
- Follow-up unit slice after those fixes: 11 passed (`test_providers.py`, `test_rag_pipeline.py`).
- Playwright: 6 passed.
- The historical README split (82 unit / 29 integration / 8 e2e / 16 security) was not re-counted by marker in this session. Do not add those rows to 140.

## Gaps

- No test installs or downloads `BAAI/bge-small-en-v1.5`.
- No automated test calls Groq. The live script is manual and spends tokens.
- Playwright does not open every studio page; it covers auth, upload, ask, tenant isolation, and mobile overflow. The other pages are implemented against the same API client.
