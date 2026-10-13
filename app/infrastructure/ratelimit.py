"""Rate limiting: fixed-window counters in Redis with an in-memory fallback.

Limits are applied per authenticated user (or per client IP before auth).
Rate-limit failures degrade open (Redis outage must not take the API down);
this tradeoff is documented in docs/SECURITY.md.
"""

from __future__ import annotations

import time

import structlog
from redis.asyncio import Redis

from app.core.config import RateLimitSettings
from app.infrastructure.observability.metrics import RATE_LIMIT_REJECTED

logger = structlog.stdlib.get_logger("ratelimit")


class RateLimiter:
    def __init__(self, redis: Redis | None, settings: RateLimitSettings) -> None:
        self.redis = redis
        self.settings = settings
        self._memory: dict[str, tuple[int, float]] = {}

    async def check(self, *, key: str, limit_per_minute: int) -> tuple[bool, int, int]:
        """Return (allowed, remaining, retry_after_seconds)."""
        if not self.settings.enabled or limit_per_minute <= 0:
            return True, 0, 0
        window = 60
        now = time.time()
        bucket = int(now // window)
        redis_key = f"ratelimit:{key}:{bucket}"
        reset_in = int(window - (now % window)) + 1

        if self.redis is not None:
            try:
                count = await self.redis.incr(redis_key)
                if count == 1:
                    await self.redis.expire(redis_key, window + 5)
                allowed = count <= limit_per_minute * self.settings.burst_multiplier
                if not allowed:
                    RATE_LIMIT_REJECTED.inc()
                return allowed, max(0, limit_per_minute - count), reset_in
            except Exception as exc:
                logger.warning("ratelimit_redis_failed", error=exc.__class__.__name__)
                # fall through to in-memory limiter

        # In-memory fallback (single-process correctness only).
        current, window_start = self._memory.get(key, (0, bucket))
        if window_start != bucket:
            current, window_start = 0, bucket
        current += 1
        self._memory[key] = (current, window_start)
        if len(self._memory) > 100_000:  # bound memory from unauthenticated abuse
            cutoff = bucket - 2
            self._memory = {k: v for k, v in self._memory.items() if v[1] >= cutoff}
        allowed = current <= limit_per_minute * self.settings.burst_multiplier
        if not allowed:
            RATE_LIMIT_REJECTED.inc()
        return allowed, max(0, limit_per_minute - current), reset_in
