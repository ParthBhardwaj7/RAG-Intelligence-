"""Redis-backed query answer cache.

Cache key includes (version, user, model, retrieval config, document ids AND
each document's content_hash) so any document change, config change, or model
change misses naturally. Keys are per-user — answers are never shared across
users, and a user can only hit their own key.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import structlog
from redis.asyncio import Redis

from app.core.config import CacheSettings, RetrievalSettings

logger = structlog.stdlib.get_logger("cache.query")


class QueryCache:
    def __init__(self, redis: Redis | None, settings: CacheSettings) -> None:
        self.redis = redis
        self.settings = settings

    def build_key(
        self,
        *,
        user_id: str,
        query: str,
        document_ids: list[str],
        document_hashes: list[str],
        retrieval: RetrievalSettings,
        model: str,
        embedding_model: str = "",
    ) -> str:
        parts = [
            self.settings.cache_version,
            user_id,
            model,
            embedding_model,
            retrieval.strategy,
            str(retrieval.enable_reranker),
            str(retrieval.rerank_candidate_count),
            str(retrieval.final_context_count),
            ",".join(sorted(document_ids)),
            ",".join(sorted(document_hashes)),
            query.strip().lower(),
        ]
        digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()
        return f"cache:query:{digest}"

    async def get(self, key: str) -> dict[str, Any] | None:
        if self.redis is None or not self.settings.query_cache_enabled:
            return None
        try:
            raw = await self.redis.get(key)
        except Exception as exc:
            logger.warning("cache_get_failed", error=exc.__class__.__name__)
            return None
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    async def set(self, key: str, value: dict[str, Any]) -> None:
        if self.redis is None or not self.settings.query_cache_enabled:
            return
        try:
            await self.redis.set(key, json.dumps(value, default=str), ex=self.settings.query_cache_ttl_seconds)
        except Exception as exc:
            logger.warning("cache_set_failed", error=exc.__class__.__name__)
