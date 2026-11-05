# Bugs and fixes

Date: 2026-10-19. Each item was observed in this session.

| Bug | Evidence | Fix |
|---|---|---|
| Ingestion `drain_once` waited out `max_seconds` (60s) after the job finished | Full pytest hung. Queue depth used `XLEN`, which still counts acknowledged messages. | `RedisStreamQueue.depth` is consumer-group lag + pending + retry zset size. Missing group falls back to `XLEN` plus retries. Redis errors return 0. |
| JSON logs crashed at startup | `TypeError` because `JSONRenderer` and a custom lambda both passed `default=str`. | `_json_dumps` uses `setdefault` so a caller-supplied `default` is kept. |
| Studio e2e could not start | Fixture `report_pdf_bytes` exists only in `test_full_flow.py`. | Studio tests use `sample_pdf_bytes`. |
| Pytest could pick up Groq from a developer `.env` | pydantic-settings prefers process env over the env file, but an unset variable still reads `.env`. | `tests/conftest.py` assigns `LLM_PROVIDER=offline` and `EMBEDDING_PROVIDER=deterministic` before importing the app. |
| Keyword retrieval raised `MissingGreenlet` on the live path | Log `hybrid_keyword_leg_failed` while building `LoadedChunk` from `row.document.public_id` (lazy relationship). | Chunk source uses `doc_{document_id.hex}` and does not touch the relationship. Hybrid then keeps both legs. |
| `llama-3.3-70b-versatile` is not on this Groq account | `404` `model_not_found`. Account model list had no Llama 3.3 id. | Default `GROQ_CHAT_MODEL` is `openai/gpt-oss-20b`. The old id remains in the price table for anyone who still has it. |
| Langfuse keys in `.env` were invisible | `LangfuseSettings` had an env prefix and no env file. Nested settings do not inherit the root env file. `langfuse_configured` was false while Groq (which sets `env_file`) worked. | `LangfuseSettings` now sets `env_file=".env"`. |
| Langfuse traces never opened | `langfuse_trace_failed` `AttributeError`. Langfuse 4.16 `start_observation` returns a span. The tracer called `__enter__` on it. | Root and child spans use `start_as_current_observation`. The next live run printed trace `3ec7b6de1118e321ac8b123d66540560`. |
| Playwright hit the wrong server | Port 3000 answered a different app and the test stayed on `/`. | `playwright.config.ts` uses port 3010 and does not reuse a server. |
| Playwright fixture path | `__dirname is not defined` under ESM. | `fileURLToPath(import.meta.url)`. |
| Strict locator on `sample.pdf` | The notice and the row both matched. | The spec clicks the link role, then looks for `READY` inside that row. |
| Mobile nav | Sidebar links are `hidden` until Menu. Upload timed out. | Spec opens the menu when the link is not visible. |
| Live script print | `UnicodeEncodeError` on U+202F in the model answer under cp1252. | The script prints ASCII with replacement characters. |

## Left as known limits

- bcrypt cost 12 dominates a 25-user Locust window. Not changed.
- Rate-limit Redis errors fail open to per-process memory. Documented, not changed.
- `npm audit` findings were not patched.
- fastembed is optional and was not installed.
