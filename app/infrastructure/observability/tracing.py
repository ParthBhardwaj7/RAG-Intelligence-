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
    """Wraps a Langfuse context manager. `start_observation` is not a context manager in v4."""

    def __init__(self, context_manager: Any, truncate: int) -> None:
        self._context_manager = context_manager
        self._span: Any = None
        self._truncate = truncate
        self._open = False

    def _clip(self, value: object) -> object:
        if isinstance(value, str) and len(value) > self._truncate:
            return value[: self._truncate] + "…[truncated]"
        return value

    def _ensure(self) -> Any:
        if not self._open:
            self._span = self._context_manager.__enter__()
            self._open = True
        return self._span

    def update(self, **kwargs: object) -> _LangfuseObservation:
        try:
            clean = {k: self._clip(v) for k, v in kwargs.items()}
            self._ensure().update(**clean)
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("langfuse_update_failed", error=exc.__class__.__name__)
        return self

    def __enter__(self) -> _LangfuseObservation:
        self._ensure()
        return self

    def __exit__(self, *exc: object) -> None:
        self._close(exc if exc else None)

    def end(self) -> None:
        self._close(None)

    def _close(self, exc: tuple[object, ...] | None) -> None:
        if not self._open:
            return
        try:
            if exc:
                self._context_manager.__exit__(*exc)
            else:
                self._context_manager.__exit__(None, None, None)
        except Exception:  # pragma: no cover - defensive
            pass
        self._open = False


class LangfuseTrace:
    """A single query-level trace with nested observations."""

    def __init__(self, client: Any, *, truncate_chars: int, root: Any) -> None:
        self._client = client
        self._truncate = truncate_chars
        self._root = root
        self._closed = False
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
        context_manager = self._safe(
            lambda: self._client.start_as_current_observation(name=name, as_type=as_type, **kwargs)
        )
        if context_manager is None:
            return _NoopObservation()
        return _LangfuseObservation(context_manager, self._truncate)

    def _clip(self, value: object) -> object:
        if isinstance(value, str) and len(value) > self._truncate:
            return value[: self._truncate] + "…[truncated]"
        return value

    def finish(self, metadata: dict | None = None, output: object = None, level: str = "DEFAULT") -> None:
        if self._closed:
            return
        try:
            self._client.update_current_span(metadata=metadata, output=self._clip(output), level=level)
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("langfuse_finish_failed", error=exc.__class__.__name__)
        try:
            self._root.__exit__(None, None, None)
        except Exception:  # pragma: no cover - defensive
            pass
        self._closed = True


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
            meta = dict(metadata or {})
            if user_id:
                meta["user_id"] = user_id
            root = self._client.start_as_current_observation(
                name=name,
                as_type="span",
                metadata=meta,
                input=input_query,
            )
            root.__enter__()
            return LangfuseTrace(
                self._client,
                truncate_chars=self.settings.max_chunk_chars_logged,
                root=root,
            )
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
