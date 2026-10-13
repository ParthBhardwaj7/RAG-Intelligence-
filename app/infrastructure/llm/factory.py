"""LLM provider factory (delegates to embeddings.factory's shared logic)."""

from __future__ import annotations

from app.core.config import OpenAISettings
from app.infrastructure.llm.base import LLMProvider


def build_llm_provider(settings: OpenAISettings) -> LLMProvider:
    from app.infrastructure.embeddings.factory import build_llm_provider as _build

    return _build(settings)
