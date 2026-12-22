"""Unit tests for NVIDIA NIM provider, 40 RPM rate limiting, and Fallback LLM failover."""

from __future__ import annotations

import time
from unittest.mock import AsyncMock

import pytest

from app.core.config import (
    EmbeddingSelectionSettings,
    GroqSettings,
    LLMSelectionSettings,
    NvidiaSettings,
    Settings,
)
from app.core.exceptions import LLMError
from app.infrastructure.embeddings.factory import build_llm_provider, resolve_llm_choice
from app.infrastructure.llm.base import LLMMessage, LLMResult, LLMUsage
from app.infrastructure.llm.fallback_provider import FallbackLLMProvider
from app.infrastructure.llm.groq_provider import GroqChatProvider
from app.infrastructure.llm.nvidia_provider import NvidiaChatProvider, SlidingWindowRateLimiter


def test_nvidia_settings_defaults():
    settings = NvidiaSettings(api_key="nvapi-test-key")
    assert settings.base_url == "https://integrate.api.nvidia.com/v1"
    assert settings.chat_model == "nvidia/nemotron-3-ultra-550b-a55b"
    assert settings.requests_per_minute == 40


def test_resolve_llm_choice_prefers_explicit_provider():
    settings_nvidia = Settings(
        llm=LLMSelectionSettings(provider="nvidia"),
        groq=GroqSettings(api_key="gsk-test"),
        nvidia=NvidiaSettings(api_key="nvapi-test"),
        embedding=EmbeddingSelectionSettings(provider="deterministic"),
    )
    assert resolve_llm_choice(settings_nvidia) == "nvidia"


def test_factory_builds_fallback_provider_when_nvidia_is_primary():
    settings = Settings(
        llm=LLMSelectionSettings(provider="nvidia"),
        groq=GroqSettings(api_key="gsk-test-key"),
        nvidia=NvidiaSettings(api_key="nvapi-test-key", chat_model="nvidia/nemotron-3-ultra-550b-a55b"),
        embedding=EmbeddingSelectionSettings(provider="deterministic"),
    )
    provider = build_llm_provider(settings)
    assert isinstance(provider, FallbackLLMProvider)
    assert provider.model_name == "nvidia/nemotron-3-ultra-550b-a55b"
    assert isinstance(provider.primary, NvidiaChatProvider)
    assert provider.primary.rpm_limit == 40
    assert isinstance(provider.backup, GroqChatProvider)


def test_factory_builds_fallback_provider_when_groq_is_primary():
    settings = Settings(
        llm=LLMSelectionSettings(provider="groq"),
        groq=GroqSettings(api_key="gsk-test-key"),
        nvidia=NvidiaSettings(api_key="nvapi-test-key"),
        embedding=EmbeddingSelectionSettings(provider="deterministic"),
    )
    provider = build_llm_provider(settings)
    assert isinstance(provider, FallbackLLMProvider)
    assert isinstance(provider.primary, GroqChatProvider)
    assert isinstance(provider.backup, NvidiaChatProvider)
    assert provider.backup.rpm_limit == 40


@pytest.mark.asyncio
async def test_sliding_window_rate_limiter_rpm_enforcement():
    limiter = SlidingWindowRateLimiter(requests_per_minute=2)
    start = time.monotonic()
    await limiter.acquire()
    await limiter.acquire()
    elapsed = time.monotonic() - start
    assert elapsed < 0.2
    assert len(limiter.timestamps) == 2


@pytest.mark.asyncio
async def test_fallback_uses_primary_when_healthy():
    primary = AsyncMock()
    primary.model_name = "nvidia/nemotron-3-ultra-550b-a55b"
    primary.generate.return_value = LLMResult(
        text="Response from Nemotron 3 Ultra",
        usage=LLMUsage(
            model="nvidia/nemotron-3-ultra-550b-a55b",
            input_tokens=10,
            output_tokens=5,
            latency_ms=50.0,
            estimated_cost_usd=0.001,
        ),
    )

    backup = AsyncMock()
    backup.model_name = "backup-groq-model"

    fallback = FallbackLLMProvider(primary=primary, backup=backup)
    messages = [LLMMessage(role="user", content="Hello")]

    result = await fallback.generate(messages)
    assert result.text == "Response from Nemotron 3 Ultra"
    assert primary.generate.called
    assert not backup.generate.called


@pytest.mark.asyncio
async def test_fallback_activates_backup_when_primary_fails():
    primary = AsyncMock()
    primary.model_name = "nvidia/nemotron-3-ultra-550b-a55b"
    primary.generate.side_effect = LLMError("Rate limit 429 exceeded or upstream error")

    backup = AsyncMock()
    backup.model_name = "backup-groq-model"
    backup.generate.return_value = LLMResult(
        text="Response from Groq backup",
        usage=LLMUsage(
            model="backup-groq-model", input_tokens=10, output_tokens=5, latency_ms=80.0, estimated_cost_usd=0.002
        ),
        raw={},
    )

    fallback = FallbackLLMProvider(primary=primary, backup=backup)
    messages = [LLMMessage(role="user", content="Hello")]

    result = await fallback.generate(messages)
    assert result.text == "Response from Groq backup"
    assert primary.generate.called
    assert backup.generate.called
    assert result.raw.get("fallback_active") is True
