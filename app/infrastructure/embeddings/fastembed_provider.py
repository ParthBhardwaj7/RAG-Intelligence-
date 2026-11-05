"""Local embedding provider using fastembed (ONNX).

No API key is required. The model is loaded on first use. If the optional
`fastembed` package is not installed, the factory falls back to deterministic
hash embeddings instead of failing boot.
"""

from __future__ import annotations

import asyncio
import time

from app.infrastructure.embeddings.base import EmbeddingProvider, EmbeddingResult, EmbeddingUsage


class FastEmbedProvider(EmbeddingProvider):
    def __init__(self, model_id: str = "BAAI/bge-small-en-v1.5", dimensions: int = 384) -> None:
        self.model_id = model_id
        self.dimensions = dimensions
        self.model_name = f"fastembed:{model_id}:{dimensions}"
        self._model: object | None = None

    def _load(self) -> object:
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_id)
        return self._model

    def _embed_sync(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        vectors = []
        for vector in model.embed(texts):  # type: ignore[attr-defined]
            values = vector.tolist()
            if len(values) != self.dimensions:
                self.dimensions = len(values)
                self.model_name = f"fastembed:{self.model_id}:{self.dimensions}"
            vectors.append(values)
        return vectors

    async def embed_documents(self, texts: list[str]) -> EmbeddingResult:
        if not texts:
            return EmbeddingResult([], EmbeddingUsage(self.model_name, 0, 0.0, 0.0))
        start = time.perf_counter()
        vectors = await asyncio.to_thread(self._embed_sync, texts)
        latency = (time.perf_counter() - start) * 1000
        tokens = sum(max(len(text) // 4, 1) for text in texts)
        return EmbeddingResult(vectors, EmbeddingUsage(self.model_name, tokens, latency, 0.0))

    async def embed_query(self, text: str) -> EmbeddingResult:
        return await self.embed_documents([text])

    async def health_check(self) -> bool:
        return True
