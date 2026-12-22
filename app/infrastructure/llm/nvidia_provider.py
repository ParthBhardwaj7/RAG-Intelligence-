"""NVIDIA NIM chat provider with client-side rate limiting.

NVIDIA NIM exposes an OpenAI-compatible chat API (https://integrate.api.nvidia.com/v1).
This wrapper provides automatic token accounting, sliding-window RPM rate-limiting,
and acts as a reliable backup when primary providers fail or face rate limits.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque

import structlog

from app.core.config import NvidiaSettings, OpenAISettings
from app.core.exceptions import LLMError
from app.infrastructure.llm.base import LLMMessage, LLMResult
from app.infrastructure.llm.openai_provider import OpenAIChatProvider

logger = structlog.stdlib.get_logger("llm.nvidia")


class SlidingWindowRateLimiter:
    """Sliding-window rate limiter ensuring requests stay below threshold per 60s."""

    def __init__(self, requests_per_minute: int) -> None:
        self.rpm = requests_per_minute
        self.interval = 60.0
        self.timestamps: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        if self.rpm <= 0:
            return

        async with self._lock:
            now = time.monotonic()
            while self.timestamps and now - self.timestamps[0] >= self.interval:
                self.timestamps.popleft()

            if len(self.timestamps) >= self.rpm:
                oldest = self.timestamps[0]
                sleep_needed = max(0.0, self.interval - (now - oldest) + 0.05)
                logger.warning(
                    "nvidia_rpm_threshold_reached_throttling",
                    rpm=self.rpm,
                    active_in_window=len(self.timestamps),
                    sleep_seconds=round(sleep_needed, 2),
                )
                await asyncio.sleep(sleep_needed)
                now = time.monotonic()
                while self.timestamps and now - self.timestamps[0] >= self.interval:
                    self.timestamps.popleft()

            self.timestamps.append(time.monotonic())


class NvidiaChatProvider(OpenAIChatProvider):
    provider_label = "nvidia"

    def __init__(self, settings: NvidiaSettings) -> None:
        if not settings.api_key:
            raise LLMError("NVIDIA API key is not configured", safe_detail="LLM provider is not configured")
        shim = OpenAISettings(
            api_key=settings.api_key,
            base_url=settings.base_url,
            chat_model=settings.chat_model,
            llm_timeout_seconds=settings.timeout_seconds,
            chat_price_per_mtoken=settings.chat_price_per_mtoken,
        )
        super().__init__(shim)
        self.model_name = settings.chat_model
        self.rpm_limit = settings.requests_per_minute
        self._limiter = SlidingWindowRateLimiter(settings.requests_per_minute)

    async def generate(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        timeout_seconds: float | None = None,
    ) -> LLMResult:
        await self._limiter.acquire()
        return await super().generate(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
        )
