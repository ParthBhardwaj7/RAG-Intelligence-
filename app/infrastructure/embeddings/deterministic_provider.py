"""Deterministic embedding provider for tests, evaluation, and offline demos.

Hashes character n-grams into a fixed-dimensional L2-normalised vector. Not
semantically deep, but *deterministic and monotonic in lexical overlap* —
enough to test retrieval behaviour end-to-end without network access or API
keys, and to compare chunking strategies on identical footing.
"""

from __future__ import annotations

import hashlib
import math
import re
import time

from app.infrastructure.embeddings.base import (
    EmbeddingProvider,
    EmbeddingResult,
    EmbeddingUsage,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NGRAM_SIZES = (1, 2, 3)


class DeterministicEmbeddingProvider(EmbeddingProvider):
    model_name = "deterministic-hash-256"

    def __init__(self, dimensions: int = 256) -> None:
        if dimensions < 64:
            raise ValueError("dimensions must be >= 64 to limit collisions")
        self.dimensions = dimensions
        self.model_name = f"deterministic-hash-{dimensions}"

    def _vectorise(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        lowered = text.lower()
        tokens = _TOKEN_RE.findall(lowered)
        grams: list[str] = []
        for size in _NGRAM_SIZES:
            grams.extend(" ".join(tokens[i : i + size]) for i in range(len(tokens) - size + 1))
        # Weight rare-ish long grams slightly higher; every gram gets >= 1.
        weights = {g: 1.0 + 0.1 * len(g) for g in grams}
        for gram, weight in weights.items():
            digest = hashlib.sha256(gram.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign * weight
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    async def embed_documents(self, texts: list[str]) -> EmbeddingResult:
        start = time.perf_counter()
        vectors = [self._vectorise(t) for t in texts]
        latency = (time.perf_counter() - start) * 1000
        tokens = sum(len(t) // 4 for t in texts)
        return EmbeddingResult(
            vectors=vectors,
            usage=EmbeddingUsage(self.model_name, tokens, latency, 0.0),
        )

    async def embed_query(self, text: str) -> EmbeddingResult:
        return await self.embed_documents([text])

    async def health_check(self) -> bool:
        return True
