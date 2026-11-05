"""Structured JSON logging via structlog.

Every log line carries request context (`request_id`, route, method) or worker
context (`job_id`, `document_id`, `stage`). Secrets are filtered out before
serialization.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any

import structlog

_REDACTED_KEYS = {
    "password",
    "token",
    "access_token",
    "refresh_token",
    "api_key",
    "authorization",
    "secret",
    "jwt_secret",
    "openai_api_key",
    "groq_api_key",
    "langfuse_secret_key",
    "langfuse_public_key",
    "cookie",
    "set-cookie",
}


def _redact_processor(_logger: Any, _method: str, event_dict: structlog.typing.EventDict) -> structlog.typing.EventDict:
    """Drop or mask values whose keys look secret-bearing."""
    for key in list(event_dict):
        if key.lower() in _REDACTED_KEYS:
            event_dict[key] = "[REDACTED]"
    return event_dict


def configure_logging(level: str = "INFO", *, json_output: bool = True) -> None:
    """Configure structlog + stdlib logging once per process."""
    shared_processors: list[structlog.typing.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        _redact_processor,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    renderer: structlog.typing.Processor
    if json_output:
        renderer = structlog.processors.JSONRenderer(serializer=_json_dumps)
    else:
        renderer = structlog.dev.ConsoleRenderer()

    structlog.configure(
        processors=[*shared_processors, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        wrapper_class=structlog.stdlib.BoundLogger,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())

    # Align noisy third-party loggers with the configured level.
    for name in ("uvicorn.access", "uvicorn.error", "uvicorn", "httpx", "chromadb", "openai"):
        logging.getLogger(name).handlers.clear()
        logging.getLogger(name).propagate = True


def _json_dumps(payload: Any, **kwargs: Any) -> str:
    """Serialize logs without colliding with structlog's own default= argument."""
    kwargs.setdefault("default", str)
    return json.dumps(payload, **kwargs)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)  # type: ignore[no-any-return]
