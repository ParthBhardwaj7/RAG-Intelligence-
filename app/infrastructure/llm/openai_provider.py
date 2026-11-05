"""OpenAI chat-completion provider with retry, timeout, token + cost tracking."""

from __future__ import annotations

import time

import structlog
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError
from openai.types.chat import ChatCompletion
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from app.core.config import OpenAISettings
from app.core.exceptions import LLMError, LLMTimeoutError
from app.infrastructure.llm.base import LLMMessage, LLMProvider, LLMResult, LLMUsage
from app.infrastructure.observability.metrics import LLM_LATENCY, record_cost, record_tokens

logger = structlog.stdlib.get_logger("llm.openai")

_RETRYABLE = (APITimeoutError, APIConnectionError, RateLimitError)


class OpenAIChatProvider(LLMProvider):
    def __init__(self, settings: OpenAISettings) -> None:
        if not settings.api_key:
            raise LLMError("OpenAI API key is not configured", safe_detail="LLM provider is not configured")
        self.settings = settings
        self.model_name = settings.chat_model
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
        retry=retry_if_exception(lambda exc: OpenAIChatProvider._retryable(exc)),
        stop=stop_after_attempt(4),
        wait=wait_exponential_jitter(initial=1, max=20),
        reraise=True,
    )
    async def _create(self, messages: list[LLMMessage], *, temperature: float, max_tokens: int) -> ChatCompletion:
        try:
            return await self._client.chat.completions.create(
                model=self.settings.chat_model,
                messages=[{"role": m.role, "content": m.content} for m in messages],  # type: ignore[misc]
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except APITimeoutError as exc:
            raise LLMTimeoutError("LLM request timed out", safe_detail="Answer generation timed out") from exc
        except APIStatusError as exc:
            if exc.status_code == 429:
                logger.warning("llm_rate_limited", model=self.settings.chat_model)
                raise exc
            raise LLMError("LLM request failed", safe_detail="The language model rejected the request") from exc

    async def generate(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        timeout_seconds: float | None = None,
    ) -> LLMResult:
        start = time.perf_counter()
        try:
            response = await self._create(messages, temperature=temperature, max_tokens=max_tokens)
        except APIStatusError as exc:
            raise LLMError("LLM request failed", safe_detail="The language model rejected the request") from exc
        latency_ms = (time.perf_counter() - start) * 1000
        LLM_LATENCY.labels(model=self.settings.chat_model).observe(latency_ms / 1000)

        choice = response.choices[0]
        text = choice.message.content or ""
        usage = response.usage
        input_tokens = getattr(usage, "prompt_tokens", 0) if usage else 0
        output_tokens = getattr(usage, "completion_tokens", 0) if usage else 0
        cost = self._estimate_cost(input_tokens, output_tokens)
        record_tokens(self.settings.chat_model, input_tokens, output_tokens)
        record_cost(self.settings.chat_model, "generation", cost)

        return LLMResult(
            text=text,
            usage=LLMUsage(self.settings.chat_model, input_tokens, output_tokens, latency_ms, cost),
            finish_reason=choice.finish_reason or "stop",
        )

    def _estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        prices = self.settings.chat_price_per_mtoken.get(self.settings.chat_model)
        if prices is None:
            return 0.0
        input_price, output_price = prices
        return input_tokens / 1e6 * input_price + output_tokens / 1e6 * output_price

    async def health_check(self) -> bool:
        try:
            await self._client.chat.completions.create(
                model=self.settings.chat_model,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=5,
            )
            return True
        except Exception:
            return False
