"""Groq chat provider.

Groq exposes an OpenAI-compatible chat API and does not serve embeddings.
This wrapper reuses the OpenAI client, retry policy, and cost accounting.
"""

from __future__ import annotations

from app.core.config import GroqSettings, OpenAISettings
from app.core.exceptions import LLMError
from app.infrastructure.llm.openai_provider import OpenAIChatProvider


class GroqChatProvider(OpenAIChatProvider):
    provider_label = "groq"

    def __init__(self, settings: GroqSettings) -> None:
        if not settings.api_key:
            raise LLMError("Groq API key is not configured", safe_detail="LLM provider is not configured")
        shim = OpenAISettings(
            api_key=settings.api_key,
            base_url=settings.base_url,
            chat_model=settings.chat_model,
            llm_timeout_seconds=settings.timeout_seconds,
            chat_price_per_mtoken=settings.chat_price_per_mtoken,
        )
        super().__init__(shim)
        self.model_name = settings.chat_model
