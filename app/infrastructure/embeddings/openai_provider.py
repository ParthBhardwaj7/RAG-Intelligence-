"""OpenAI embedding provider.

Handles batching, transient-failure retries with exponential backoff, rate
limits (429), timeouts, token accounting, and cost estimation. Never sends one
request per chunk: inputs are batched to `embedding_batch_size`.
"""

from __future__ import annotations

import asyncio
import time

import structlog
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from app.core.config import OpenAISettings
from app.core.exceptions import EmbeddingError
from app.infrastructure.embeddings.base import EmbeddingProvider, EmbeddingResult, EmbeddingUsage
from app.infrastructure.observability.metrics import EMBEDDING_LATENCY, record_cost, record_tokens

logger = structlog.stdlib.get_logger("embeddings.openai")

_RETRYABLE = (APITimeoutError, APIConnectionError, RateLimitError)


class OpenAIEmbeddingProvider(EmbeddingProvider):
    def __init__(self, settings: OpenAISettings) -> None:
        if not settings.api_key:
            raise EmbeddingError("OpenAI API key is not configured", safe_detail="Embedding provider is not configured")
        self.settings = settings
        self.dimensions = settings.embedding_dimensions
        self.model_name = f"{settings.embedding_model}:{settings.embedding_dimensions}"
        self._client = AsyncOpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url,
            organization=settings.org_id,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,  # tenacity owns retry policy
        )

    @staticmethod
    def _retryable(exc: BaseException) -> bool:
        if isinstance(exc, _RETRYABLE):
            return True
        return isinstance(exc, APIStatusError) and exc.status_code == 429

    @retry(
        retry=retry_if_exception(lambda exc: OpenAIEmbeddingProvider._retryable(exc)),
        stop=stop_after_attempt(4),
        wait=wait_exponential_jitter(initial=1, max=20),
        reraise=True,
    )
    async def _embed_batch(self, texts: list[str]) -> tuple[list[list[float]], int]:
        try:
            response = await self._client.embeddings.create(
                model=self.settings.embedding_model,
                input=texts,
                dimensions=self.settings.embedding_dimensions,
            )
        except APIStatusError as exc:
            if exc.status_code == 429:
                logger.warning("embedding_rate_limited", model=self.settings.embedding_model)
            raise EmbeddingError(
                "Embedding request failed", safe_detail="Embedding provider rejected the request"
            ) from exc
        vectors = [item.embedding for item in response.data]
        tokens = response.usage.total_tokens if response.usage else 0
        return vectors, tokens

    async def embed_documents(self, texts: list[str]) -> EmbeddingResult:
        if not texts:
            return EmbeddingResult([], EmbeddingUsage(self.model_name, 0, 0.0, 0.0))
        start = time.perf_counter()
        all_vectors: list[list[float]] = []
        total_tokens = 0
        batch_size = self.settings.embedding_batch_size
        # Run batches sequentially: OpenAI rate limits are per-minute and
        # interleaving batches only increases 429 risk for large jobs.
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            vectors, tokens = await self._embed_batch(batch)
            all_vectors.extend(vectors)
            total_tokens += tokens
        latency_ms = (time.perf_counter() - start) * 1000
        EMBEDDING_LATENCY.labels(kind="document").observe(latency_ms / 1000)
        cost = self._estimate_cost(total_tokens)
        record_tokens(self.model_name, total_tokens, 0)
        record_cost(self.model_name, "embedding", cost)
        return EmbeddingResult(
            vectors=all_vectors,
            usage=EmbeddingUsage(self.model_name, total_tokens, latency_ms, cost),
        )

    async def embed_query(self, text: str) -> EmbeddingResult:
        start = time.perf_counter()
        vectors, tokens = await self._embed_batch([text])
        latency_ms = (time.perf_counter() - start) * 1000
        EMBEDDING_LATENCY.labels(kind="query").observe(latency_ms / 1000)
        cost = self._estimate_cost(tokens)
        record_tokens(self.model_name, tokens, 0)
        record_cost(self.model_name, "embedding", cost)
        return EmbeddingResult(vectors, EmbeddingUsage(self.model_name, tokens, latency_ms, cost))

    def _estimate_cost(self, total_tokens: int) -> float:
        price = self.settings.embedding_price_per_mtoken.get(self.settings.embedding_model)
        if price is None:
            return 0.0
        return total_tokens / 1_000_000 * price

    async def health_check(self) -> bool:
        try:
            await self._client.embeddings.create(model=self.settings.embedding_model, input=["health"], dimensions=64)
            return True
        except Exception:
            return False


async def wait_before_retry(seconds: float) -> None:
    """Exposed for tests; asyncio.sleep indirection."""
    await asyncio.sleep(seconds)
