"""Chunking strategy benchmark.

Benchmarks FixedSize 256/512/1024 and Recursive 512/1024 on the fixture
document: retrieval quality (Recall@5, MRR, NDCG@5), end-to-end retrieval
latency, chunk counts, and estimated embedding token usage / cost.

All strategies are evaluated on identical footing (same embedder, same
questions). Results are written to evaluation/reports/chunking_benchmark.json
— only numbers actually produced by this run appear in reports.

Usage: python -m evaluation.runners.chunking_benchmark
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from pathlib import Path

from evaluation.runners.metrics import RankedItem, cosine_similarity, evaluate_ranking, mean


async def run(dataset_path: Path, out_path: Path) -> dict:
    from app.domain.ingestion.chunking.fixed_size import FixedSizeChunker
    from app.domain.ingestion.chunking.recursive import RecursiveCharacterChunker
    from app.domain.ingestion.pdf_parser import PDFParser
    from app.infrastructure.embeddings.deterministic_provider import (
        DeterministicEmbeddingProvider,
    )

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    pdf_path = dataset_path.parent / dataset["fixture_document"]
    doc_id = f"doc_{uuid.uuid4().hex}"

    parsed = await PDFParser().parse(pdf_path.read_bytes(), document_id=doc_id,
                                     filename=pdf_path.name)
    pages = [(p.page_number, p.text) for p in parsed.pages if p.text]
    embedder = DeterministicEmbeddingProvider(dimensions=256)

    configurations = [
        ("fixed-256", FixedSizeChunker(256, 32)),
        ("fixed-512", FixedSizeChunker(512, 64)),
        ("fixed-1024", FixedSizeChunker(1024, 128)),
        ("recursive-512", RecursiveCharacterChunker(512, 64)),
        ("recursive-1024", RecursiveCharacterChunker(1024, 150)),
    ]

    report: dict = {
        "dataset": dataset["name"],
        "provider": embedder.model_name,
        "pages": parsed.page_count,
        "questions": len(dataset["questions"]),
        "note": "Deterministic hash embeddings: relative comparison between "
                "configurations is valid; absolute numbers will differ with "
                "production embeddings.",
        "configurations": {},
    }

    for name, chunker in configurations:
        t0 = time.perf_counter()
        chunks = chunker.chunk(doc_id, pages, filename=pdf_path.name)
        chunking_ms = (time.perf_counter() - t0) * 1000

        embed_start = time.perf_counter()
        vectors = (await embedder.embed_documents([c.content for c in chunks])).vectors
        embed_ms = (time.perf_counter() - embed_start) * 1000
        token_estimate = sum(c.token_estimate for c in chunks)

        per_question = []
        for q in dataset["questions"]:
            relevant_pages = {s["page"] for s in q["expected_sources"]}
            qvec = (await embedder.embed_query(q["question"])).vectors[0]
            scored = sorted(
                ((c, cosine_similarity(qvec, v)) for c, v in zip(chunks, vectors, strict=False)),
                key=lambda pair: pair[1], reverse=True,
            )
            ranked = [
                RankedItem(key=c.chunk_id, page=c.page_number, score=s)
                for c, s in scored[:10]
            ]
            bundle = evaluate_ranking(ranked, relevant_pages, ks=(1, 3, 5, 10))
            per_question.append(bundle.as_dict())

        report["configurations"][name] = {
            "chunk_size": chunker.chunk_size,
            "overlap": chunker.overlap,
            "chunk_count": len(chunks),
            "avg_chunk_chars": round(mean([len(c.content) for c in chunks]), 1),
            "estimated_tokens": token_estimate,
            "estimated_embedding_cost_usd": round(token_estimate / 1e6 * 0.02, 6),
            "chunking_ms": round(chunking_ms, 2),
            "embedding_ms": round(embed_ms, 2),
            "recall@1": round(mean([q["recall"]["@1"] for q in per_question]), 4),
            "recall@5": round(mean([q["recall"]["@5"] for q in per_question]), 4),
            "mrr": round(mean([q["mrr"] for q in per_question]), 4),
            "ndcg@5": round(mean([q["ndcg"]["@5"] for q in per_question]), 4),
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    dataset = Path("evaluation/dataset/rag_eval_dataset.json")
    out = Path("evaluation/reports/chunking_benchmark.json")
    results = asyncio.run(run(dataset, out))
    print(f"{'config':>15} {'chunks':>7} {'recall@5':>9} {'mrr':>7} {'ndcg@5':>8} "
          f"{'tokens':>8} {'embed_ms':>9}")
    for name, s in results["configurations"].items():
        print(f"{name:>15} {s['chunk_count']:>7} {s['recall@5']:>9.3f} {s['mrr']:>7.3f} "
              f"{s['ndcg@5']:>8.3f} {s['estimated_tokens']:>8} {s['embedding_ms']:>9.1f}")


if __name__ == "__main__":
    main()
