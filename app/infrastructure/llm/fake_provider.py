"""Scripted LLM provider for tests/e2e: returns canned or rule-based answers.

It supports two modes:
  * fixed response text for every call, or
  * a callable `responder(messages) -> str` for behaviour-driven tests.
Usage accounting is simulated deterministically so cost/token plumbing is
exercised without network access.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from app.infrastructure.llm.base import LLMMessage, LLMProvider, LLMResult, LLMUsage


class FakeLLMProvider(LLMProvider):
    model_name = "fake-llm"

    def __init__(
        self,
        responder: Callable[[list[LLMMessage]], str] | str | None = None,
        *,
        input_tokens: int = 100,
        output_tokens: int = 50,
        simulated_latency_ms: float = 0.0,
    ) -> None:
        self.responder = responder
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.simulated_latency_ms = simulated_latency_ms
        self.calls: list[list[LLMMessage]] = []

    async def generate(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        timeout_seconds: float | None = None,
    ) -> LLMResult:
        self.calls.append(messages)
        if self.simulated_latency_ms:
            time.sleep(self.simulated_latency_ms / 1000)
        if callable(self.responder):
            text = self.responder(messages)
        elif isinstance(self.responder, str):
            text = self.responder
        else:
            # Echo the last user message so prompt-construction tests can assert.
            text = next((m.content for m in reversed(messages) if m.role == "user"), "")
        return LLMResult(
            text=text,
            usage=LLMUsage(self.model_name, self.input_tokens, self.output_tokens, self.simulated_latency_ms, 0.0),
        )

    async def health_check(self) -> bool:
        return True
