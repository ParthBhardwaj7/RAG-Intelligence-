"""Fallback LLM provider.

Wraps a primary provider with an automatic backup fallback. When the primary
provider raises an error (e.g. rate limit 429, timeout, connection failure, 5xx),
it automatically switches to the backup provider so queries do not fail.
"""

from __future__ import annotations

import structlog

from app.infrastructure.llm.base import LLMMessage, LLMProvider, LLMResult

logger = structlog.stdlib.get_logger("llm.fallback")


class FallbackLLMProvider(LLMProvider):
    """Composite LLM provider providing transparent high-availability failover."""

    def __init__(self, primary: LLMProvider, backup: LLMProvider) -> None:
        self.primary = primary
        self.backup = backup
        self.model_name = primary.model_name

    async def generate(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        timeout_seconds: float | None = None,
    ) -> LLMResult:
        try:
            return await self.primary.generate(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_seconds=timeout_seconds,
            )
        except Exception as exc:
            logger.warning(
                "primary_llm_failed_activating_backup_fallback",
                primary=self.primary.model_name,
                backup=self.backup.model_name,
                error_type=exc.__class__.__name__,
                error=str(exc),
            )
            result = await self.backup.generate(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_seconds=timeout_seconds,
            )
            if result.raw is not None:
                result.raw["fallback_active"] = True
                result.raw["primary_error"] = str(exc)
            return result

    async def health_check(self) -> bool:
        if await self.primary.health_check():
            return True
        return await self.backup.health_check()
