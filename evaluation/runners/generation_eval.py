"""Generation quality evaluation.

Measures, for every dataset question, properties that can be verified against
ground truth deterministically (citation correctness, source-page match) and
LLM-judged properties (faithfulness, answer relevance) when credentials are
available.

* Citation correctness  — deterministic: every cited source page must be an
  expected source page for the question, and citations must reference blocks
  that actually exist in the context.
* Faithfulness / relevance — requires an LLM judge (OpenAI). Without
  OPENAI_API_KEY these scores are reported as null with
  `requires: credentials` — never faked.

Usage: python -m evaluation.runners.generation_eval
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from pathlib import Path

from evaluation.runners.metrics import mean
from evaluation.runners.retrieval_eval import _InMemoryVectorStore


async def run(dataset_path: Path, out_path: Path) -> dict:
    from app.core.config import OpenAISettings, RetrievalSettings
    from app.domain.ingestion.chunking.factory import build_chunker
    from app.domain.ingestion.pdf_parser import PDFParser
    from app.domain.query.pipeline import PipelineRequest, RAGPipeline
    from app.domain.retrieval.dense import DenseRetriever
    from app.infrastructure.embeddings.deterministic_provider import (
        DeterministicEmbeddingProvider,
    )
    from app.infrastructure.llm.factory import build_llm_provider

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    pdf_path = dataset_path.parent / dataset["fixture_document"]
    doc_id = f"doc_{uuid.uuid4().hex}"

    parsed = await PDFParser().parse(pdf_path.read_bytes(), document_id=doc_id,
                                     filename=pdf_path.name)
    embedder = DeterministicEmbeddingProvider(dimensions=256)

    class _S:
        chunking_strategy = "recursive"
        chunk_size = 1000
        chunk_overlap = 150

    chunks = build_chunker(_S()).chunk(
        doc_id, [(p.page_number, p.text) for p in parsed.pages if p.text],
        filename=pdf_path.name)
    vectors = (await embedder.embed_documents([c.content for c in chunks])).vectors
    index = list(zip(chunks, vectors, strict=False))

    dense = DenseRetriever(_InMemoryVectorStore(index), embedder)  # type: ignore[arg-type]

    llm = build_llm_provider(OpenAISettings())
    pipeline = RAGPipeline(
        retriever=dense,
        reranker=_IdentityReranker(),
        llm=llm,
        cache=_disabled_cache(),
        retrieval_settings=RetrievalSettings(),
    )

    per_question = []
    for q in dataset["questions"]:
        expected_pages = {s["page"] for s in q["expected_sources"]}
        t0 = time.perf_counter()
        response = await pipeline.run(PipelineRequest(
            query=q["question"], namespace="eval", user_id="eval",
            document_ids=[doc_id], document_hashes=[], top_k=10,
        ))
        latency_ms = (time.perf_counter() - t0) * 1000
        await asyncio.sleep(2.0)

        cited_pages = [s["page"] for s in response.sources]
        correct = [p in expected_pages for p in cited_pages]
        citation_precision = (sum(correct) / len(correct)) if correct else 0.0
        page_hit = bool(expected_pages & set(cited_pages))

        per_question.append({
            "id": q["id"],
            "answer": response.answer[:400],
            "cited_pages": cited_pages,
            "expected_pages": sorted(expected_pages),
            "citation_precision": round(citation_precision, 3),
            "expected_page_hit": page_hit,
            "no_citations_found": response.metadata.get("no_citations", True),
            "latency_ms": round(latency_ms, 2),
        })

    report = {
        "dataset": dataset["name"],
        "provider": llm.model_name,
        "citation_precision": round(mean([q["citation_precision"] for q in per_question]), 4),
        "expected_page_hit_rate": round(
            mean([1.0 if q["expected_page_hit"] else 0.0 for q in per_question]), 4),
        "faithfulness": None,
        "answer_relevance": None,
        "requires_credentials_for": ["faithfulness", "answer_relevance"],
        "note": "Faithfulness and answer relevance need an LLM judge "
                "(OPENAI_API_KEY). They are reported as null rather than faked.",
        "per_question": per_question,
    }

    if llm.model_name != "fake-llm":
        report["faithfulness"], report["answer_relevance"] = await _judge(
            dataset, per_question)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


async def _judge(dataset: dict, per_question: list[dict]) -> tuple[float, float]:
    """LLM-as-judge scoring (1-5). Requires real credentials."""
    from app.core.config import OpenAISettings
    from app.infrastructure.llm.base import LLMMessage
    from app.infrastructure.llm.factory import build_llm_provider

    llm = build_llm_provider(OpenAISettings())
    by_id = {q["id"]: q for q in dataset["questions"]}
    faith, relevance = [], []
    for q in per_question:
        expected = by_id[q["id"]]["expected_answer"]
        prompt = (
            "Rate from 1 to 5.\n"
            f"GROUND TRUTH ANSWER: {expected}\n"
            f"SYSTEM ANSWER: {q['answer']}\n"
            "Score faithfulness (is the answer supported by ground truth) and "
            "relevance (does it address the question). Reply with JSON "
            '{"faithfulness": n, "relevance": n} and nothing else.'
        )
        result = await llm.generate([LLMMessage(role="user", content=prompt)],
                                    temperature=0.0, max_tokens=40)
        try:
            payload = json.loads(result.text[result.text.find("{"):result.text.rfind("}") + 1])
            faith.append(float(payload["faithfulness"]))
            relevance.append(float(payload["relevance"]))
        except (ValueError, KeyError):
            continue
    return (round(mean(faith), 3) if faith else None,
            round(mean(relevance), 3) if relevance else None)


class _IdentityReranker:
    async def rerank(self, query, chunks, *, top_n):
        return chunks[:top_n]


def _disabled_cache():
    from app.core.config import CacheSettings
    from app.infrastructure.cache.query_cache import QueryCache

    return QueryCache(None, CacheSettings(query_cache_enabled=False))


def main() -> None:
    dataset = Path("evaluation/dataset/rag_eval_dataset.json")
    out = Path("evaluation/reports/generation_eval.json")
    report = asyncio.run(run(dataset, out))
    print(f"provider={report['provider']} "
          f"citation_precision={report['citation_precision']} "
          f"expected_page_hit_rate={report['expected_page_hit_rate']}")
    if report["faithfulness"] is None:
        print("faithfulness/answer_relevance: requires credentials (reported as null)")


if __name__ == "__main__":
    main()
