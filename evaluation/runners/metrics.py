"""Shared retrieval-metric implementations (pure Python, no external deps).

Metrics operate on ranked chunk lists where a chunk is *relevant* iff its page
is one of the question's expected pages.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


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


def evaluate_ranking(ranked: list[RankedItem], relevant_pages: set[int],
                     *, ks: tuple[int, ...] = (1, 3, 5, 10)) -> MetricBundle:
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


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def cosine_similarity(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=False))
