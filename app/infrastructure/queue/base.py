"""Job queue interface (implemented with Redis Streams)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(slots=True)
class QueueMessage:
    id: str  # stream entry id
    data: dict = field(default_factory=dict)


class JobQueue(ABC):
    """Durable at-least-once queue with visibility-timeout recovery.

    Semantics relied upon by the worker:
      * `claim` returns each message to exactly one consumer in the group.
      * `reclaim_stale` hands back messages whose consumer died mid-job.
      * `ack` removes the message from the pending list.
      * `enqueue_at` schedules a delayed redelivery (retry with backoff).
    """

    @abstractmethod
    async def ensure_group(self) -> None: ...

    @abstractmethod
    async def enqueue(self, data: dict) -> str: ...

    @abstractmethod
    async def enqueue_at(self, data: dict, not_before_epoch: float) -> None: ...

    @abstractmethod
    async def poll_due(self, *, now_epoch: float, limit: int = 16) -> int:
        """Move due scheduled messages onto the main stream; returns count."""

    @abstractmethod
    async def claim(self, consumer_name: str, *, count: int = 1, block_ms: int = 0) -> list[QueueMessage]: ...

    @abstractmethod
    async def reclaim_stale(self, consumer_name: str, *, idle_ms: int, count: int = 8) -> list[QueueMessage]: ...

    @abstractmethod
    async def ack(self, message_id: str) -> None: ...

    @abstractmethod
    async def depth(self) -> int: ...
