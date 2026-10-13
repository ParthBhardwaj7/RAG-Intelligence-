"""Langfuse tracing for the RAG pipeline.

Produces this trace per query (Langfuse v4 / OTel API):

    query
     ├── cache_check
     ├── query_embedding
     ├── retrieval        (strategy, candidates, scores)
     ├── reranking        (candidate_count -> final_count)
     ├── prompt_construction
     └── llm_generation   (model, usage, cost)

Design rules:
  * Observability must never break the pipeline: every call is defensive.
  * Document content is truncated before export (no full-document upload).
  * Without credentials the tracer is a no-op with the same interface.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import structlog

from app.core.config import LangfuseSettings

logger = structlog.stdlib.get_logger("observability.langfuse")


class _NoopObservation:
    def __enter__(self) -> _NoopObservation:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def update(self, **kwargs: object) -> _NoopObservation:
        return self

    def end(self, **kwargs: object) -> _NoopObservation:
        return self


class _NoopTrace:
    trace_id: str | None = None

    def observation(self, name: str, **kwargs: object) -> _NoopObservation:
        return _NoopObservation()

    def update(self, **kwargs: object) -> None:
        return None

    def finish(self, **kwargs: object) -> None:
        return None


class _LangfuseObservation:
    def __init__(self, obs: Any, truncate: int) -> None:
        self._obs = obs
        self._truncate = truncate

    def _clip(self, value: object) -> object:
        if isinstance(value, str) and len(value) > self._truncate:
            return value[: self._truncate] + "…[truncated]"
        return value

    def update(self, **kwargs: object) -> _LangfuseObservation:
        try:
            clean = {k: self._clip(v) for k, v in kwargs.items()}
            self._obs.update(**clean)
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("langfuse_update_failed", error=exc.__class__.__name__)
        return self

    def __enter__(self) -> _LangfuseObservation:
        self._obs.__enter__()
        return self

    def __exit__(self, *exc: object) -> None:
        try:
            self._obs.__exit__(*exc)
        except Exception:  # pragma: no cover - defensive
            pass

    def end(self) -> None:
        try:
            self._obs.end()
        except Exception:  # pragma: no cover - defensive
            pass


class LangfuseTrace:
    """A single query-level trace with nested observations."""

    def __init__(self, client: Any, *, truncate_chars: int) -> None:
        self._client = client
        self._truncate = truncate_chars
        self.trace_id: str | None = self._safe(lambda: client.get_current_trace_id())

    def _safe(self, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("langfuse_call_failed", error=exc.__class__.__name__)
            return None

    def observation(
        self, name: str, as_type: str = "span", **kwargs: object
    ) -> _LangfuseObservation | _NoopObservation:
        obs = self._safe(lambda: self._client.start_observation(name=name, as_type=as_type, **kwargs))
        if obs is None:
            return _NoopObservation()
        return _LangfuseObservation(obs, self._truncate)

    def _clip(self, value: object) -> object:
        if isinstance(value, str) and len(value) > self._truncate:
            return value[: self._truncate] + "…[truncated]"
        return value

    def finish(self, metadata: dict | None = None, output: object = None, level: str = "DEFAULT") -> None:
        try:
            self._client.update_current_span(metadata=metadata, output=self._clip(output), level=level)
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("langfuse_finish_failed", error=exc.__class__.__name__)


class _NoopTracer:
    def trace_query(self, **kwargs: object) -> _NoopTrace:
        return _NoopTrace()

    def flush(self) -> None:
        return None

    @property
    def enabled(self) -> bool:
        return False


class LangfuseTracer:
    def __init__(self, settings: LangfuseSettings) -> None:
        self.settings = settings
        self._client: Any | None = None
        self.enabled = False
        if settings.enabled and settings.public_key and settings.secret_key:
            try:
                from langfuse import Langfuse

                self._client = Langfuse(
                    public_key=settings.public_key,
                    secret_key=settings.secret_key,
                    host=settings.host,
                    sample_rate=settings.sample_rate,
                )
                self.enabled = True
            except Exception as exc:
                logger.warning("langfuse_init_failed", error=exc.__class__.__name__)
                self._client = None

    def trace_query(
        self,
        *,
        name: str = "rag-query",
        request_id: str | None = None,
        user_id: str | None = None,
        metadata: dict | None = None,
        input_query: str | None = None,
    ) -> LangfuseTrace | _NoopTrace:
        if self._client is None:
            return _NoopTrace()
        try:
            obs = self._client.start_observation(
                name=name,
                as_type="span",
                metadata=metadata or {},
            )
            obs.__enter__()
            # Root observation acts as the trace; enrich with ids.
            try:
                self._client.update_current_observation(
                    input=input_query,
                )
            except Exception:
                pass
            return LangfuseTrace(self._client, truncate_chars=self.settings.max_chunk_chars_logged)
        except Exception as exc:
            logger.warning("langfuse_trace_failed", error=exc.__class__.__name__)
            return _NoopTrace()

    def flush(self) -> None:
        if self._client is not None:
            try:
                self._client.flush()
            except Exception:  # pragma: no cover - defensive
                pass


def build_tracer(settings: LangfuseSettings) -> LangfuseTracer | _NoopTracer:
    """Return a Langfuse tracer when configured, else a no-op."""
    if settings.enabled and settings.public_key and settings.secret_key:
        return LangfuseTracer(settings)
    return _NoopTracer()
