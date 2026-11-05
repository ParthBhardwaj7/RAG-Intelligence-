# UI implementation report

Date: 2026-10-19. App: `web/`, package name RAG Intelligence Studio. Vite, React, TypeScript, Tailwind. The API origin serves `web/dist` when that directory exists. Vite's dev server proxies `/api`, `/health`, `/ready`, and `/metrics` to `127.0.0.1:8000`.

## Pages

Auth (register and login), documents with drag-and-drop upload, real status labels (`UPLOADED`, `PROCESSING`, `CHUNKING`, `EMBEDDING`, `INDEXING`, `READY`, `FAILED`), document detail with chunks, Ask with citations, estimated cost, cache flag, and the insufficient-evidence sentence, overview from `GET /api/v1/studio/summary`, activity, usage, health, retrieval explorer (`POST /api/v1/query/inspect`), evaluation lab, and read-only settings. The provider and Langfuse indicator come from `GET /api/v1/settings`. The token is kept in `sessionStorage`. A 401 clears it and returns to `/login`.

The sidebar is navy and the workspace is light. Below the desktop breakpoint the nav links stay hidden until Menu is pressed. Playwright's mobile test uses that control.

Usage shows estimated cost. Offline mode reports actual provider spend as `0.0` because the fake LLM did not call a billed API. The live Groq check is outside the UI and used the price table, not a provider invoice.

No page invents a metric when the summary payload is empty. Query stats on the summary are labeled as the recent 200 rows.

## Verification

- `npm run lint` and `npm run build` succeeded.
- Playwright `web/e2e/studio.spec.ts` on `http://127.0.0.1:3010`: 6 passed. Covered auth, bad login, protected routes, upload to `READY`, ask, tenant isolation, and no horizontal overflow on a narrow viewport.
- Port 3000 was already serving a different app (`data-theme=dark`). The suite does not reuse an existing server.
- Success screenshots were not saved. Failure artifacts from earlier red runs may still sit under `web/test-results` (gitignored). This report does not treat those as pictures of the finished UI.

## Not done

- `npm audit`: 7 vulnerabilities (2 moderate, 5 high). Not force-fixed.
- The Docker build that compiles the UI was not run, so the image path is unproven even though the Dockerfile copies `web/dist`.
