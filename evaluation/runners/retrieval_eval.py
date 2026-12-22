"""Retrieval quality evaluation.

Ingests the fixture document through the real ingestion components (parser ->
chunker -> embeddings -> in-memory vector index), then runs every dataset
question through the configured retrieval strategy and computes Recall@K,
Precision@K, MRR, and NDCG@K against page-level ground truth.

Provider note: with no OPENAI_API_KEY the runner uses the deterministic
hash-based embeddings — the *relative* comparison between strategies and
chunkers is valid, absolute quality with real embeddings requires credentials.

Usage:
    python -m evaluation.runners.retrieval_eval \
        [--dataset evaluation/dataset/rag_eval_dataset.json] \
        [--out evaluation/reports/retrieval_eval.json]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from pathlib import Path

from evaluation.runners.metrics import RankedItem, cosine_similarity, evaluate_ranking, mean


async def run(dataset_path: Path, out_path: Path) -> dict:
    from app.domain.ingestion.chunking.factory import build_chunker
    from app.domain.ingestion.pdf_parser import PDFParser
    from app.infrastructure.embeddings.deterministic_provider import (
        DeterministicEmbeddingProvider,
    )

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    fixture_name = dataset["fixture_document"]
    pdf_path = dataset_path.parent / fixture_name
    doc_id = f"doc_{uuid.uuid4().hex}"
    # Only the fixture document is indexed here, and relevance is judged by page
    # number alone. Questions whose ground truth lives in another document (the
    # multi-document benchmark) would be scored against the wrong pages, so they
    # are left out of this single-document run.
    questions = [
        q
        for q in dataset["questions"]
        if all(s.get("document", fixture_name) == fixture_name for s in q["expected_sources"])
    ]

    parser = PDFParser()
    parsed = await parser.parse(pdf_path.read_bytes(), document_id=doc_id,
                                filename=pdf_path.name)

    embedder = DeterministicEmbeddingProvider(dimensions=256)

    results: dict = {
        "dataset": dataset["name"],
        "provider": embedder.model_name,
        "pages": parsed.page_count,
        "questions": len(questions),
        "skipped_other_documents": len(dataset["questions"]) - len(questions),
        "strategies": {},
    }

    class _S:  # strategy-config shim
        chunking_strategy = "recursive"
        chunk_size = 1000
        chunk_overlap = 150

    for strategy in ("dense", "keyword", "hybrid"):
        from app.domain.retrieval.base import RetrievalRequest
        from app.domain.retrieval.dense import DenseRetriever
        from app.domain.retrieval.hybrid import HybridRetriever
        from app.domain.retrieval.keyword import KeywordRetriever

        started = time.perf_counter()

        # (Re)chunk and index per strategy run for clean timing.
        chunker = build_chunker(_S())
        chunks = chunker.chunk(doc_id, [(p.page_number, p.text) for p in parsed.pages if p.text],
                               filename=pdf_path.name)
        vectors = (await embedder.embed_documents([c.content for c in chunks])).vectors
        index = list(zip(chunks, vectors, strict=False))

        async def keyword_source(document_ids: list[str], _index=tuple(index)):
            from app.domain.retrieval.keyword import LoadedChunk

            return [
                LoadedChunk(chunk_id=c.chunk_id, document_id=c.document_id,
                            page_number=c.page_number, chunk_index=c.chunk_index,
                            content=c.content)
                for c, _ in _index
            ]

        dense = DenseRetriever(_InMemoryVectorStore(index), embedder)
        keyword = KeywordRetriever(keyword_source)

        from app.core.config import RetrievalSettings

        if strategy == "dense":
            retriever = dense
        elif strategy == "keyword":
            retriever = keyword
        else:
            retriever = HybridRetriever(dense, keyword, RetrievalSettings())

        per_question = []
        for q in questions:
            relevant_pages = {s["page"] for s in q["expected_sources"]}
            t0 = time.perf_counter()
            hits = await retriever.retrieve(
                RetrievalRequest(namespace="eval", query=q["question"], top_k=10,
                                 document_ids=[doc_id])
            )
            latency_ms = (time.perf_counter() - t0) * 1000
            ranked = [
                RankedItem(key=h.chunk_id, page=h.page_number, score=h.score)
                for h in hits
            ]
            bundle = evaluate_ranking(ranked, relevant_pages, ks=(1, 3, 5, 10))
            per_question.append({
                "id": q["id"],
                "latency_ms": round(latency_ms, 2),
                "hits": len(ranked),
                **bundle.as_dict(),
            })

        elapsed = time.perf_counter() - started
        results["strategies"][strategy] = {
            "chunks": len(chunks),
            "avg_latency_ms": round(mean([q["latency_ms"] for q in per_question]), 2),
            "indexing_seconds": round(elapsed, 3),
            "recall@1": round(mean([q["recall"]["@1"] for q in per_question]), 4),
            "recall@5": round(mean([q["recall"]["@5"] for q in per_question]), 4),
            "precision@5": round(mean([q["precision"]["@5"] for q in per_question]), 4),
            "mrr": round(mean([q["mrr"] for q in per_question]), 4),
            "ndcg@5": round(mean([q["ndcg"]["@5"] for q in per_question]), 4),
            "per_question": per_question,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


class _InMemoryVectorStore:
    """Minimal vector index mirroring the Chroma store's contract for eval."""

    def __init__(self, index: list) -> None:
        self.index = index

    async def similarity_search(self, namespace: str, query_vector: list[float],
                                *, top_k: int = 10, document_ids=None,
                                doc_version=None, document_versions=None) -> list:
        from app.infrastructure.vectorstore.base import ScoredChunk

        scored = []
        for chunk, vec in self.index:
            sim = cosine_similarity(query_vector, vec)
            scored.append(ScoredChunk(id=chunk.chunk_id, text=chunk.content,
                                      score=sim, distance=1 - sim,
                                      metadata={"document_id": chunk.document_id,
                                                "page_number": chunk.page_number,
                                                "chunk_index": chunk.chunk_index,
                                                "filename": "aurora_report.pdf"}))
        scored.sort(key=lambda s: s.score, reverse=True)
        return scored[:top_k]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path,
                        default=Path("evaluation/dataset/rag_eval_dataset.json"))
    parser.add_argument("--out", type=Path,
                        default=Path("evaluation/reports/retrieval_eval.json"))
    args = parser.parse_args()
    results = asyncio.run(run(args.dataset, args.out))
    for name, s in results["strategies"].items():
        print(f"{name:>8}: recall@5={s['recall@5']:.3f} mrr={s['mrr']:.3f} "
              f"ndcg@5={s['ndcg@5']:.3f} latency={s['avg_latency_ms']:.1f}ms")


if __name__ == "__main__":
    main()
