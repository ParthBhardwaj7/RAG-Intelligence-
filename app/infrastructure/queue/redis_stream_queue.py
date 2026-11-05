"""Redis Streams job queue.

Why Redis Streams (vs Lists or a broker): consumer groups give us
at-least-once delivery, per-consumer pending lists, and XAUTOCLAIM recovery
when a worker crashes mid-job — without adding RabbitMQ/Kafka to the stack.
The database remains the source of truth for job state; the stream is a
delivery mechanism only.
"""

from __future__ import annotations

import json
from typing import Any

import structlog
from redis.asyncio import Redis
from redis.exceptions import ResponseError

from app.core.exceptions import QueueError
from app.infrastructure.queue.base import JobQueue, QueueMessage

logger = structlog.stdlib.get_logger("queue.redis")


class RedisStreamQueue(JobQueue):
    def __init__(
        self,
        redis: Redis,
        *,
        stream_key: str,
        consumer_group: str,
        retry_zset_key: str = "ingestion:retry",
    ) -> None:
        self.redis = redis
        self.stream_key = stream_key
        self.consumer_group = consumer_group
        self.retry_zset_key = retry_zset_key

    async def ensure_group(self) -> None:
        try:
            await self.redis.xgroup_create(self.stream_key, self.consumer_group, id="0", mkstream=True)
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise QueueError("Failed to create consumer group") from exc
        except Exception as exc:
            raise QueueError("Redis unavailable") from exc

    async def enqueue(self, data: dict) -> str:
        payload: dict[str, str] = {k: json.dumps(v) if isinstance(v, (dict, list)) else str(v) for k, v in data.items()}
        try:
            result = await self.redis.xadd(self.stream_key, payload)  # type: ignore[arg-type]
            return str(result)
        except Exception as exc:
            raise QueueError("Failed to enqueue job") from exc

    async def enqueue_at(self, data: dict, not_before_epoch: float) -> None:
        member = json.dumps(data)
        try:
            await self.redis.zadd(self.retry_zset_key, {member: not_before_epoch})
        except Exception as exc:
            raise QueueError("Failed to schedule retry") from exc

    async def poll_due(self, *, now_epoch: float, limit: int = 16) -> int:
        """Atomically move due retry members back onto the stream."""
        moved = 0
        try:
            due = await self.redis.zrangebyscore(self.retry_zset_key, "-inf", now_epoch, start=0, num=limit)
        except Exception as exc:
            raise QueueError("Redis unavailable") from exc
        for member in due:
            # ZREM is the atomic claim: only one worker wins a given member.
            removed = await self.redis.zrem(self.retry_zset_key, str(member))
            if not removed:
                continue
            data = json.loads(str(member))
            await self.enqueue(data)
            moved += 1
        return moved

    async def claim(self, consumer_name: str, *, count: int = 1, block_ms: int = 0) -> list[QueueMessage]:
        try:
            response = await self.redis.xreadgroup(
                self.consumer_group,
                consumer_name,
                {self.stream_key: ">"},
                count=count,
                block=block_ms or None,
            )
        except Exception as exc:
            raise QueueError("Redis unavailable") from exc
        return self._parse(response)

    async def reclaim_stale(self, consumer_name: str, *, idle_ms: int, count: int = 8) -> list[QueueMessage]:
        """Claim messages pending for a dead/idle consumer for too long."""
        try:
            result = await self.redis.xautoclaim(
                self.stream_key,
                self.consumer_group,
                consumer_name,
                min_idle_time=idle_ms,
                start_id="0-0",
                count=count,
            )
        except Exception as exc:
            raise QueueError("Redis unavailable") from exc
        # redis-py >=5 returns (next_start_id, [(id, {field: value}), ...], [deleted])
        entries: list = []
        if isinstance(result, (tuple, list)) and len(result) >= 2:
            entries = result[1] or []
        messages: list[QueueMessage] = []
        for entry_id, payload in entries:
            if not isinstance(payload, dict):
                continue
            messages.append(QueueMessage(id=entry_id, data=self._decode(payload)))
        return messages

    async def ack(self, message_id: str) -> None:
        try:
            await self.redis.xack(self.stream_key, self.consumer_group, message_id)
        except Exception as exc:
            raise QueueError("Failed to ack message") from exc

    async def depth(self) -> int:
        """Unread lag plus pending and scheduled retries.

        Stream length is not used: acknowledged messages stay in the stream
        until trimmed, so XLEN grows forever and would pin the worker's drain
        loop and the studio queue metric.
        """
        try:
            retry_count = int(await self.redis.zcard(self.retry_zset_key))
            try:
                groups = await self.redis.xinfo_groups(self.stream_key)
            except ResponseError:
                return retry_count
            group = next((item for item in groups if item.get("name") == self.consumer_group), None)
            if group is None:
                return int(await self.redis.xlen(self.stream_key)) + retry_count
            lag = int(group.get("lag") or 0)
            pending = int(group.get("pending") or 0)
            return lag + pending + retry_count
        except Exception:
            return 0

    @staticmethod
    def _parse(response: Any) -> list[QueueMessage]:
        messages: list[QueueMessage] = []
        if not response:
            return messages
        for _stream_name, entries in response:
            for entry_id, payload in entries:
                messages.append(QueueMessage(id=entry_id, data=RedisStreamQueue._decode(payload)))
        return messages

    @staticmethod
    def _decode(payload: dict) -> dict:
        data: dict = {}
        for key, value in payload.items():
            if isinstance(value, bytes):
                value = value.decode("utf-8", errors="replace")
            key = key.decode() if isinstance(key, bytes) else key
            if isinstance(value, str) and value[:1] in ("{", "["):
                try:
                    data[key] = json.loads(value)
                    continue
                except json.JSONDecodeError:
                    pass
            data[key] = value
        return data
