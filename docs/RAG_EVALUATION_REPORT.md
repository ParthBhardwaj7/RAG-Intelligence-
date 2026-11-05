# RAG evaluation report

Date: 2026-10-19.

## What this session actually measured

One live document, one grounded question, one repeat, one unsupported question. Chat was Groq `openai/gpt-oss-20b`. Embeddings were `deterministic-hash-256` because `.env` set `EMBEDDING_PROVIDER=deterministic` and `fastembed` is not installed. Hash embeddings are not semantic retrieval. Do not read the grounded hit as a dense-quality score.

Fixture text in `web/e2e/fixtures/sample.pdf`: "Aurora Dynamics reported total revenue of 4.2 billion dollars in fiscal year 2025."

| Case | Result |
|---|---|
| Ingestion | 1 page, 1 chunk, status `READY`. Stage timings included index about 3.6s and embed about 1.6ms (hash embeddings are cheap; the time is the Chroma HTTP upsert). |
| Grounded question | Answer named 4.2 billion dollars and fiscal year 2025 and ended with `[1]`. One source. Estimated cost `0.000082` USD from the configured price table (`0.10` / `0.50` per 1M input/output tokens for this model). |
| Repeat | Cache hit. The second call did not log another full generation. |
| Unsupported patent question | Model returned exactly `I don't have enough information in the provided documents to answer this.` Retrieval still attached 1 source. Empty sources happen only when the pipeline has no context blocks (`pipeline.py` no-context return). |

Trace `3ec7b6de1118e321ac8b123d66540560` was created after the Langfuse v4 client was switched to `start_as_current_observation`. An earlier attempt logged `langfuse_trace_failed` / `AttributeError` because `start_observation` returns a span, not a context manager, and the code called `__enter__` on it.

## What was not re-run

- `python -m evaluation.runners.retrieval_eval`
- `python -m evaluation.runners.generation_eval`
- `python -m evaluation.runners.chunking_benchmark`

JSON files already in `evaluation/reports/` are from earlier deterministic runs. The Recall@5 / MRR / NDCG table in the README is that earlier offline comparison. It was not regenerated after the provider split. Faithfulness and answer-relevance judges were not run against Groq in this session.

`POST /api/v1/evaluation/runs` with `mode=live` is rejected with a validation error when the process LLM is `fake-llm`. Offline pytest therefore cannot silently spend Groq tokens from that route. A live eval run was not started.

## Local embeddings

`EMBEDDING_PROVIDER=auto` prefers `BAAI/bge-small-en-v1.5` (384 dimensions) via fastembed and falls back to deterministic hash embeddings on `ImportError`. The fallback is implemented. It was not executed against a downloaded model. Collection names include an 8-character fingerprint of model name and dimension, so a later switch to fastembed will not mix vectors into the hash collection.
