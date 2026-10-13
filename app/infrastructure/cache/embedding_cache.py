"""Redis-backed embedding cache.

Maps (model, chunk content hash) -> vector so identical chunk text across
documents or re-ingestions never pays for a second embedding call. Falls back
to "no cache" silently when Redis is unavailable.
"""

from __future__ import annotations

import json

import structlog
from redis.asyncio import Redis

from app.core.config import IngestionSettings

logger = structlog.stdlib.get_logger("cache.embeddings")


class EmbeddingCache:
    def __init__(self, redis: Redis | None, settings: IngestionSettings) -> None:
        self.redis = redis
        self.settings = settings

    def _key(self, model: str, content_hash: str) -> str:
        return f"cache:emb:{model}:{content_hash}"

    async def get_many(self, model: str, hashes: list[str]) -> dict[str, list[float]]:
        if self.redis is None or not hashes:
            return {}
        keys = [self._key(model, h) for h in hashes]
        try:
            values = await self.redis.mget(keys)
        except Exception as exc:
            logger.debug("embedding_cache_get_failed", error=exc.__class__.__name__)
            return {}
        found: dict[str, list[float]] = {}
        for content_hash, raw in zip(hashes, values, strict=False):
            if raw is None:
                continue
            try:
                found[content_hash] = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                continue
        return found

    async def set_many(self, model: str, vectors_by_hash: dict[str, list[float]]) -> None:
        if self.redis is None or not vectors_by_hash:
            return
        try:
            pipeline = self.redis.pipeline()
            ttl = self.settings.embedding_cache_ttl_seconds
            for content_hash, vector in vectors_by_hash.items():
                pipeline.set(self._key(model, content_hash), json.dumps(vector), ex=ttl)
            await pipeline.execute()
        except Exception as exc:
            logger.debug("embedding_cache_set_failed", error=exc.__class__.__name__)
