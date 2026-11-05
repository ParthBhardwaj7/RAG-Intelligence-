# Security test report

Date: 2026-10-19. Scope is the controls exercised in this workspace, plus the follow-up Redis outage check.

## Controls that held

- Pytest forces offline chat and deterministic embeddings before importing the app. A Groq key in `.env` did not become the test LLM.
- Studio and document routes resolve the caller from the JWT and load rows with the user id. `tests/e2e/test_studio_api.py` expects 404 when tenant B asks for tenant A's document. Playwright registers a second user and does not see the first user's `sample.pdf`.
- Login failure copy is the same for a wrong password: `Incorrect email or password.`
- Evaluation report reads resolve under `evaluation/reports` and reject paths that are not `is_relative_to` that directory.
- Settings view used by the UI is read-only and does not return API keys. Mutable flag is false.
- Structlog redaction includes Groq and Langfuse key field names.
- `.env` is gitignored (`.env` and `.env.*`, with `!.env.example`). The live script prints model, status, cache flags, source counts, cost, trace id, and truncated answers. It does not print secrets.
- Rate limiting fails open to an in-memory fixed window when Redis raises. The memory map is capped at 100,000 keys.

## Redis unavailable (this session)

Command shape: `RateLimiter` with `redis://127.0.0.1:6399/0`, socket timeouts 0.4s, `burst_multiplier=1`, limit 2 per minute.

Observed:

- Each call logged `ratelimit_redis_failed` with `TimeoutError`.
- Same key: allowed, allowed, denied, denied.
- A different key's first call was allowed.

This is single-process behavior. Two API processes would not share the fallback counters. That matches `docs/SECURITY.md`: availability over a global limit during a Redis outage.

The existing unit test `TestRateLimiterMemory` covers `RateLimiter(None)` and does not open a socket. The closed-port run is the process-level check.

## Secrets

Groq and Langfuse credentials were pasted into the chat that produced `.env`. They are not copied into these reports. Rotate both keys in the provider consoles, then replace the values in `.env`. The Langfuse host in use is `https://cloud.langfuse.com`.

## Not claimed

- No penetration test, dependency CVE triage, or production threat model update beyond the existing `docs/SECURITY.md`.
- `npm audit` in `web/` reported 7 vulnerabilities (2 moderate, 5 high). `npm audit fix --force` was not run.
- S3 bucket policies were not tested. Storage backend for this work is local.
