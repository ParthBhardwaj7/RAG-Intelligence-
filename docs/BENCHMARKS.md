# Chunking Benchmark

Actual run on the 10-page fixture document (2026-10-03), 16 questions,
deterministic hash embeddings, page-level ground truth.
Source report: `evaluation/reports/chunking_benchmark.json`.

| Configuration | Chunks | Avg chunk chars | Recall@5 | MRR | NDCG@5 | Est. tokens | Embed time |
|---|---|---|---|---|---|---|---|
| fixed-256 | 41 | 232 | 0.745 | 0.709 | 0.657 | 2302 | 13.7 ms |
| fixed-512 | 21 | 466 | 0.875 | 0.757 | 0.728 | 2241 | 11.6 ms |
| fixed-1024 | 10 | 999 | 0.938 | 0.705 | 0.756 | 2067 | 9.5 ms |
| recursive-512 | 22 | 468 | 0.760 | 0.698 | 0.642 | 2255 | 14.5 ms |
| recursive-1024 | 10 | 999 | 0.938 | 0.705 | 0.756 | 2067 | 13.0 ms |

(All configs also report `estimated_embedding_cost_usd` — ≤ $0.00005 per
ingestion at these sizes with `text-embedding-3-small` pricing.)

## Reading the results

* **On this document, page-scale chunks win.** Each fact sits inside one
  paragraph on one page; 1024-char chunks keep the whole paragraph together,
  so one chunk carries the full fact and the page-level ground truth rewards
  that. 256-char chunks shatter the paragraphs, splitting context from its
  supporting sentence.
* **fixed-512 beats recursive-512 here** for the same reason: the recursive
  splitter breaks at sentence boundaries inside paragraphs, which scatters a
  fact's clause fragments slightly more than hard windows on this particular
  text.
* **Tradeoff, not a universal law.** Smaller chunks raise *precision*
  potential (less noise per context block, lower prompt cost per block) and
  matter much more for long documents with dense multi-topic pages. The
  default configuration (`recursive`, 1000 chars, 150 overlap) balances the
  two ends; the benchmark exists so the choice is measured, not guessed.

## How to rerun / extend

```bash
python scripts/generate_eval_fixture.py
python -m evaluation.runners.chunking_benchmark
```

Add a configuration by extending `configurations` in
`evaluation/runners/chunking_benchmark.py` (e.g. a `SemanticChunker` once
implemented behind `ChunkingStrategy`). With `OPENAI_API_KEY` set, rerun to
obtain production-embedding numbers — always compare within one provider
(the report records which provider produced it).
