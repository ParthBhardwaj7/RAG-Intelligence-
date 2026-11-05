"""Shared retrieval and generation metric implementations.

Covers standard IR and RAG evaluation metrics:
1. Recall@K: Whether relevant items are retrieved.
2. Precision@K: Fraction of retrieved items that are relevant.
3. MRR: Reciprocal rank of first relevant item.
4. NDCG@K: Ranking quality with discounted position gain.
5. Faithfulness: Degree to which the answer is factually grounded in retrieved context.
6. Answer Relevancy: Degree to which the answer directly addresses the query.
7. Context Precision: Fraction of retrieved chunks containing relevant evidence.
8. Context Recall: Fraction of ground truth facts present in retrieved chunks.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

_WORD_RE = re.compile(r"\w+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(slots=True)
class RankedItem:
    key: str  # unique id (chunk id)
    page: int
    score: float


@dataclass(slots=True)
class MetricBundle:
    recall_at_k: dict[int, float] = field(default_factory=dict)
    precision_at_k: dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0
    ndcg_at_k: dict[int, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "recall": {f"@{k}": round(v, 4) for k, v in self.recall_at_k.items()},
            "precision": {f"@{k}": round(v, 4) for k, v in self.precision_at_k.items()},
            "mrr": round(self.mrr, 4),
            "ndcg": {f"@{k}": round(v, 4) for k, v in self.ndcg_at_k.items()},
        }


def evaluate_ranking(
    ranked: list[RankedItem], relevant_pages: set[int], *, ks: tuple[int, ...] = (1, 3, 5, 10)
) -> MetricBundle:
    relevant_keys = {item.key for item in ranked if item.page in relevant_pages}
    total_relevant = len(relevant_keys)
    bundle = MetricBundle()

    if not relevant_pages or total_relevant == 0 or not ranked:
        for k in ks:
            bundle.recall_at_k[k] = 0.0
            bundle.precision_at_k[k] = 0.0
            bundle.ndcg_at_k[k] = 0.0
        return bundle

    for k in ks:
        top = ranked[:k]
        hits = sum(1 for item in top if item.page in relevant_pages)
        bundle.recall_at_k[k] = hits / total_relevant
        bundle.precision_at_k[k] = hits / min(k, len(ranked))

    # MRR: reciprocal rank of the first relevant item.
    rr = 0.0
    for rank, item in enumerate(ranked, start=1):
        if item.page in relevant_pages:
            rr = 1.0 / rank
            break
    bundle.mrr = rr

    # NDCG with binary gains.
    for k in ks:
        dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank, item in enumerate(ranked[:k], start=1)
            if item.page in relevant_pages
        )
        ideal_hits = min(total_relevant, k)
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
        bundle.ndcg_at_k[k] = dcg / idcg if idcg else 0.0

    return bundle


def calculate_faithfulness(answer: str, context: str) -> float:
    """Measure whether answer statements are factually supported by retrieved context.

    If answer states lack of information ('I don't have enough information'),
    faithfulness is 1.0 (no hallucinations).
    """
    ans_clean = answer.strip()
    if not ans_clean:
        return 0.0

    if "don't have enough information" in ans_clean.lower() or "not enough information" in ans_clean.lower():
        return 1.0

    ctx_lower = context.lower()
    sentences = [s.strip() for s in _SENTENCE_RE.split(ans_clean) if s.strip()]
    if not sentences:
        return 0.0

    grounded_count = 0
    for sent in sentences:
        words = [w for w in _WORD_RE.findall(sent.lower()) if len(w) > 3]
        if not words:
            grounded_count += 1
            continue
        # Check fraction of content words supported in context
        supported = sum(1 for w in words if w in ctx_lower)
        if (supported / len(words)) >= 0.65:
            grounded_count += 1

    return round(grounded_count / len(sentences), 4)


def calculate_answer_relevancy(question: str, answer: str) -> float:
    """Measure how directly the answer addresses the question."""
    ans_clean = answer.strip()
    if not ans_clean:
        return 0.0

    if "don't have enough information" in ans_clean.lower():
        # Correctly acknowledging unanswerable question
        return 1.0

    q_words = {w for w in _WORD_RE.findall(question.lower()) if len(w) > 3}
    if not q_words:
        return 1.0

    a_words = set(_WORD_RE.findall(ans_clean.lower()))
    overlap = len(q_words & a_words) / len(q_words)
    return round(min(1.0, 0.4 + 0.6 * overlap), 4)


def calculate_context_precision(retrieved_chunks: list[str], ground_truth_context: str) -> float:
    """Measure what fraction of retrieved chunks contain necessary ground truth evidence."""
    if not retrieved_chunks:
        return 0.0
    gt_words = {w for w in _WORD_RE.findall(ground_truth_context.lower()) if len(w) > 3}
    if not gt_words:
        return 1.0

    relevant_hits = 0
    for chunk in retrieved_chunks:
        c_words = set(_WORD_RE.findall(chunk.lower()))
        if len(gt_words & c_words) / len(gt_words) >= 0.4:
            relevant_hits += 1

    return round(relevant_hits / len(retrieved_chunks), 4)


def calculate_context_recall(retrieved_context: str, ground_truth_context: str) -> float:
    """Measure what fraction of the ground-truth facts are present in retrieved context."""
    gt_words = {w for w in _WORD_RE.findall(ground_truth_context.lower()) if len(w) > 3}
    if not gt_words:
        return 1.0

    ctx_words = set(_WORD_RE.findall(retrieved_context.lower()))
    recall = len(gt_words & ctx_words) / len(gt_words)
    return round(min(1.0, recall), 4)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def cosine_similarity(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=False))
