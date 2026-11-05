"""LLM provider factory."""

from __future__ import annotations

from app.core.config import OpenAISettings, Settings
from app.infrastructure.llm.base import LLMProvider


def build_llm_provider(settings: Settings | OpenAISettings | None = None) -> LLMProvider:
    from app.infrastructure.embeddings.factory import build_llm_provider as _build

    return _build(settings)
