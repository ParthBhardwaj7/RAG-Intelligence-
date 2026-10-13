"""Provider factories. When no OPENAI_API_KEY is configured the system falls
back to deterministic offline providers and logs a prominent warning — local
development and CI run fully offline; production must configure real keys."""

from __future__ import annotations

import structlog

from app.core.config import OpenAISettings
from app.infrastructure.embeddings.base import EmbeddingProvider
from app.infrastructure.llm.base import LLMProvider

logger = structlog.stdlib.get_logger("providers.factory")


def build_embedding_provider(settings: OpenAISettings) -> EmbeddingProvider:
    if settings.api_key:
        from app.infrastructure.embeddings.openai_provider import OpenAIEmbeddingProvider

        return OpenAIEmbeddingProvider(settings)
    from app.infrastructure.embeddings.deterministic_provider import (
        DeterministicEmbeddingProvider,
    )

    logger.warning(
        "OPENAI_API_KEY not configured: using deterministic offline embeddings. "
        "Retrieval quality will be lexical only; set the key for production use."
    )
    return DeterministicEmbeddingProvider(dimensions=256)


def build_llm_provider(settings: OpenAISettings) -> LLMProvider:
    if settings.api_key:
        from app.infrastructure.llm.openai_provider import OpenAIChatProvider

        return OpenAIChatProvider(settings)
    from app.infrastructure.llm.fake_provider import FakeLLMProvider

    logger.warning(
        "OPENAI_API_KEY not configured: using the offline fake LLM. "
        "Answers will be extractive stubs; set the key for production use."
    )
    return FakeLLMProvider()
