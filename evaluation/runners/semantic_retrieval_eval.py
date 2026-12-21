"""Retrieval evaluation with real semantic embeddings, answerable questions only.

`ab_retrieval_benchmark.py` uses hash embeddings and scores the 30 unanswerable
questions as perfect retrieval, which inflates every row. This runner:

- embeds with BAAI/bge-small-en-v1.5 through fastembed (local, free, no API key);
- scores only the 90 questions that have a ground-truth page;
- reports hit rate (is the right page in the top K?) and MRR;
- refuses to run the reranker row if the cross-encoder model is not installed,
  instead of silently falling back to word overlap.

    pip install -e ".[dev,local]" sentence-transformers
    python -m evaluation.runners.semantic_retrieval_eval
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

from app.core.config import RetrievalSettings
from app.domain.ingestion.chunking.recursive import RecursiveCharacterChunker
from app.domain.ingestion.pdf_parser import PDFParser
from app.domain.retrieval.base import RetrievalRequest
from app.domain.retrieval.dense import DenseRetriever
from app.domain.retrieval.hybrid import HybridRetriever
from app.domain.retrieval.keyword import KeywordRetriever, LoadedChunk
from app.domain.retrieval.rerankers.cross_encoder import CrossEncoderReranker
from app.infrastructure.embeddings.fastembed_provider import FastEmbedProvider
from evaluation.runners.metrics import mean
from evaluation.runners.retrieval_eval import _InMemoryVectorStore

DATASET = Path("evaluation/dataset/rag_benchmark_120.json")
OUTPUT = Path("evaluation/reports/semantic_retrieval_eval.json")
DOC_ID = "aurora"
CANDIDATES = 10


async def main() -> None:
    data = json.loads(DATASET.read_text(encoding="utf-8"))
    pdf_path = DATASET.parent / data["fixture_document"]
    parsed = await PDFParser().parse(
        pdf_path.read_bytes(), document_id=DOC_ID, filename=pdf_path.name
    )
    chunks = RecursiveCharacterChunker(chunk_size=400, overlap=60).chunk(
        DOC_ID, [(p.page_number, p.text) for p in parsed.pages if p.text], filename=pdf_path.name
    )

    embedder = FastEmbedProvider()
    vectors = (await embedder.embed_documents([c.content for c in chunks])).vectors
    dense = DenseRetriever(_InMemoryVectorStore(list(zip(chunks, vectors, strict=True))), embedder)  # type: ignore[arg-type]

    async def source(_: list[str]) -> list[LoadedChunk]:
        return [
            LoadedChunk(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                page_number=c.page_number,
                chunk_index=c.chunk_index,
                content=c.content,
            )
            for c in chunks
        ]

    keyword = KeywordRetriever(source)
    hybrid = HybridRetriever(dense, keyword, RetrievalSettings())
    reranker = CrossEncoderReranker()
    reranker._lazy_init()
    if reranker._model is None:
        raise SystemExit("Cross-encoder not available: pip install sentence-transformers")

    questions = [q for q in data["questions"] if q.get("expected_sources")]
    results = []
    for name, retriever in (
        ("keyword (BM25)", keyword),
        ("dense (bge-small)", dense),
        ("hybrid (RRF)", hybrid),
        ("hybrid + cross-encoder", hybrid),
    ):
        ranks: list[int | None] = []
        for q in questions:
            pages = {s["page"] for s in q["expected_sources"]}
            hits = await retriever.retrieve(
                RetrievalRequest(
                    namespace="eval", query=q["question"], top_k=CANDIDATES, document_ids=[DOC_ID]
                )
            )
            if "cross-encoder" in name:
                hits = await reranker.rerank(q["question"], hits, top_n=CANDIDATES)
            ranks.append(next((i for i, h in enumerate(hits, 1) if h.page_number in pages), None))
        row = {"strategy": name}
        for k in (1, 3, 5):
            row[f"hit_rate@{k}"] = round(mean([float(r is not None and r <= k) for r in ranks]), 4)
        row["mrr"] = round(mean([1 / r if r else 0.0 for r in ranks]), 4)
        results.append(row)
        print(row)

    OUTPUT.write_text(
        json.dumps(
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "dataset": data["name"],
                "document_pages": parsed.page_count,
                "chunks": len(chunks),
                "scored_questions": len(questions),
                "embedding_model": embedder.model_id,
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    asyncio.run(main())
