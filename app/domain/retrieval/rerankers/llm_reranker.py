"""LLM-based reranker: scores query-chunk relevance with the configured LLM.

Chunks are scored in batches; the LLM must reply with a strict JSON array of
integers 0-10. Malformed batches fall back to their input order (the reranker
must degrade gracefully, never fail the query). Citation metadata travels
unchanged — only ordering changes.
"""

from __future__ import annotations

import json
import re

import structlog

from app.domain.retrieval.base import RetrievedChunk
from app.domain.retrieval.rerankers.base import Reranker
from app.infrastructure.llm.base import LLMMessage, LLMProvider

logger = structlog.stdlib.get_logger("reranker.llm")

_BATCH_SIZE = 8

_SCORE_PROMPT = """You are a relevance judge. Rate how relevant each document passage is \
for answering the question, on an integer scale 0 (irrelevant) to 10 (directly answers it).

Reply with ONLY a JSON array of {count} integers, in the same order as the passages. \
No explanations, no markdown.

Question: {query}

Passages:
{passages}"""


class LLMReranker(Reranker):
    name = "llm"

    def __init__(self, llm: LLMProvider) -> None:
        self.llm = llm

    async def rerank(self, query: str, chunks: list[RetrievedChunk], *, top_n: int) -> list[RetrievedChunk]:
        if not chunks or top_n <= 0:
            return []
        if len(chunks) <= 1:
            return chunks[:top_n]

        scored = await self._score_all(query, chunks)
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [chunk for _, chunk in scored[:top_n]]

    async def _score_all(self, query: str, chunks: list[RetrievedChunk]) -> list[tuple[float, RetrievedChunk]]:
        results: list[tuple[float, RetrievedChunk]] = []
        for start in range(0, len(chunks), _BATCH_SIZE):
            batch = chunks[start : start + _BATCH_SIZE]
            try:
                scores = await self._score_batch(query, batch)
            except Exception as exc:
                logger.warning("rerank_batch_failed", error=exc.__class__.__name__, batch=start)
                scores = None
            if scores is None or len(scores) != len(batch):
                # Degrade to neutral ordering for this batch.
                results.extend((0.0, chunk) for chunk in batch)
            else:
                results.extend(zip(scores, batch, strict=False))
        return results

    async def _score_batch(self, query: str, batch: list[RetrievedChunk]) -> list[float] | None:
        passages = "\n".join(f"[{i + 1}] (page {c.page_number}) {c.content[:600]}" for i, c in enumerate(batch))
        prompt = _SCORE_PROMPT.format(query=query[:1000], passages=passages, count=len(batch))
        result = await self.llm.generate(
            [LLMMessage(role="user", content=prompt)],
            temperature=0.0,
            max_tokens=120,
        )
        return self._parse_scores(result.text, len(batch))

    @staticmethod
    def _parse_scores(text: str, expected: int) -> list[float] | None:
        """Extract an integer array from a possibly noisy LLM reply."""
        match = re.search(r"\[[\s\S]*?\]", text)
        if not match:
            return None
        try:
            values = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        if not isinstance(values, list) or len(values) != expected:
            return None
        scores: list[float] = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            scores.append(float(max(0, min(10, value))))
        return scores
