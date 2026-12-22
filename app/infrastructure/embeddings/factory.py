"""Provider factories.

Chat and embeddings are selected independently.

* LLM_PROVIDER=auto uses Groq when GROQ_API_KEY is set, else OpenAI, else the
  offline extractive stub.
* EMBEDDING_PROVIDER=auto uses the local fastembed model, and falls back to
  deterministic hash embeddings when that package is not installed.

Neither choice requires the other. CI sets both providers explicitly to the
offline implementations.
"""

from __future__ import annotations

import structlog

from app.core.config import OpenAISettings, Settings
from app.infrastructure.embeddings.base import EmbeddingProvider
from app.infrastructure.llm.base import LLMProvider

logger = structlog.stdlib.get_logger("providers.factory")


def resolve_llm_choice(settings: Settings) -> str:
    choice = settings.llm.provider
    if choice != "auto":
        return choice
    if settings.groq.api_key:
        return "groq"
    if settings.openai.api_key:
        return "openai"
    if getattr(settings, "nvidia", None) and settings.nvidia.api_key:
        return "nvidia"
    return "offline"


def resolve_embedding_choice(settings: Settings) -> str:
    choice = settings.embedding.provider
    if choice != "auto":
        return choice
    return "local"


def build_embedding_provider(settings: Settings | OpenAISettings) -> EmbeddingProvider:
    if isinstance(settings, OpenAISettings):
        return _embedding_from_openai(settings)
    choice = resolve_embedding_choice(settings)
    if choice == "openai":
        if not settings.openai.api_key:
            logger.warning("embedding_openai_requested_without_key")
            return _deterministic(settings.openai.embedding_dimensions)
        from app.infrastructure.embeddings.openai_provider import OpenAIEmbeddingProvider

        provider = OpenAIEmbeddingProvider(settings.openai)
        provider.model_name = f"{settings.openai.embedding_model}:{settings.openai.embedding_dimensions}"
        provider.dimensions = settings.openai.embedding_dimensions  # type: ignore[attr-defined]
        return provider
    if choice == "deterministic":
        return _deterministic(256)
    return _local_or_deterministic(settings)


def build_llm_provider(settings: Settings | OpenAISettings | None = None) -> LLMProvider:
    """Build a chat provider.

    Passing `OpenAISettings` with an API key keeps the historical OpenAI-only
    path used by unit tests. An empty OpenAI settings object consults the
    process-wide provider selection so Groq can be used without an OpenAI key.
    """
    if isinstance(settings, OpenAISettings) and settings.api_key:
        from app.infrastructure.llm.openai_provider import OpenAIChatProvider

        return OpenAIChatProvider(settings)

    full = settings if isinstance(settings, Settings) else _try_full_settings()
    if full is None:
        from app.infrastructure.llm.fake_provider import FakeLLMProvider

        return FakeLLMProvider()
    return _llm_from_settings(full)


def _llm_from_settings(settings: Settings) -> LLMProvider:
    choice = resolve_llm_choice(settings)
    primary: LLMProvider | None = None
    backup: LLMProvider | None = None

    if choice == "nvidia":
        if not settings.nvidia.api_key:
            logger.warning("llm_nvidia_requested_without_key")
            return _fake()
        from app.infrastructure.llm.nvidia_provider import NvidiaChatProvider

        logger.info("llm_provider_selected", provider="nvidia", model=settings.nvidia.chat_model)
        primary = NvidiaChatProvider(settings.nvidia)
        if settings.groq.api_key:
            from app.infrastructure.llm.groq_provider import GroqChatProvider

            backup = GroqChatProvider(settings.groq)

    elif choice == "groq":
        if not settings.groq.api_key:
            logger.warning("llm_groq_requested_without_key")
            return _fake()
        from app.infrastructure.llm.groq_provider import GroqChatProvider

        logger.info("llm_provider_selected", provider="groq", model=settings.groq.chat_model)
        primary = GroqChatProvider(settings.groq)
        if getattr(settings, "nvidia", None) and settings.nvidia.api_key:
            from app.infrastructure.llm.nvidia_provider import NvidiaChatProvider

            backup = NvidiaChatProvider(settings.nvidia)

    elif choice == "openai":
        if not settings.openai.api_key:
            logger.warning("llm_openai_requested_without_key")
            return _fake()
        from app.infrastructure.llm.openai_provider import OpenAIChatProvider

        logger.info("llm_provider_selected", provider="openai", model=settings.openai.chat_model)
        primary = OpenAIChatProvider(settings.openai)
        if getattr(settings, "nvidia", None) and settings.nvidia.api_key:
            from app.infrastructure.llm.nvidia_provider import NvidiaChatProvider

            backup = NvidiaChatProvider(settings.nvidia)

    else:
        logger.warning(
            "llm_provider_offline",
            detail="Using the extractive stub. Set NVIDIA_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY for live answers.",
        )
        return _fake()

    if primary is not None and backup is not None:
        from app.infrastructure.llm.fallback_provider import FallbackLLMProvider

        logger.info(
            "llm_provider_with_fallback_selected",
            primary=primary.model_name,
            backup=backup.model_name,
        )
        return FallbackLLMProvider(primary=primary, backup=backup)

    return primary


def _embedding_from_openai(settings: OpenAISettings) -> EmbeddingProvider:
    if settings.api_key:
        from app.infrastructure.embeddings.openai_provider import OpenAIEmbeddingProvider

        provider = OpenAIEmbeddingProvider(settings)
        provider.model_name = f"{settings.embedding_model}:{settings.embedding_dimensions}"
        provider.dimensions = settings.embedding_dimensions  # type: ignore[attr-defined]
        return provider
    logger.warning(
        "OPENAI_API_KEY not configured: using deterministic offline embeddings. "
        "Retrieval quality will be lexical only; set EMBEDDING_PROVIDER=local for semantic vectors."
    )
    return _deterministic(256)


def _local_or_deterministic(settings: Settings) -> EmbeddingProvider:
    try:
        from app.infrastructure.embeddings.fastembed_provider import FastEmbedProvider

        provider = FastEmbedProvider(settings.embedding.local_model, settings.embedding.local_dimensions)
        logger.info("embedding_provider_selected", provider="local", model=provider.model_name)
        return provider
    except ImportError:
        logger.warning(
            "fastembed_not_installed",
            detail="Falling back to deterministic hash embeddings. Install the `local` extra for semantic search.",
        )
        return _deterministic(256)


def _deterministic(dimensions: int) -> EmbeddingProvider:
    from app.infrastructure.embeddings.deterministic_provider import DeterministicEmbeddingProvider

    return DeterministicEmbeddingProvider(dimensions=dimensions)


def _fake() -> LLMProvider:
    from app.infrastructure.llm.fake_provider import FakeLLMProvider

    return FakeLLMProvider()


def _try_full_settings() -> Settings | None:
    try:
        from app.core.config import get_settings

        return get_settings()
    except Exception:
        return None
