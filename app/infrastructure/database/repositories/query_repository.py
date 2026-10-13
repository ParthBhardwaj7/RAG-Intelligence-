"""Query record repository (analytics / audit trail for RAG queries)."""

from __future__ import annotations

import uuid

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.infrastructure.database.models import QueryRecord


class QueryRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(
        self,
        *,
        user_id: uuid.UUID,
        query_text: str,
        document_ids: list[str],
        answer: str,
        latency_ms: float,
        input_tokens: int,
        output_tokens: int,
        estimated_cost: float,
        model: str,
        retrieval_count: int,
        reranked_count: int,
        cache_hit: bool,
        trace_id: str | None = None,
        request_id: str | None = None,
    ) -> QueryRecord:
        record = QueryRecord(
            user_id=user_id,
            query_text=query_text[:10000],
            document_ids=document_ids,
            answer=answer[:20000],
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost=estimated_cost,
            model=model,
            retrieval_count=retrieval_count,
            reranked_count=reranked_count,
            cache_hit=cache_hit,
            trace_id=trace_id,
            request_id=request_id,
        )
        self.session.add(record)
        await self.session.flush()
        return record

    async def list_for_user(
        self, user_id: uuid.UUID, *, limit: int = 50, offset: int = 0
    ) -> tuple[list[QueryRecord], int]:
        stmt = (
            select(QueryRecord)
            .where(QueryRecord.user_id == user_id)
            .order_by(QueryRecord.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        rows = (await self.session.execute(stmt)).scalars().all()
        total = (
            await self.session.execute(
                select(func.count()).select_from(QueryRecord).where(QueryRecord.user_id == user_id)
            )
        ).scalar_one()
        return list(rows), int(total)

    async def usage_summary(self, user_id: uuid.UUID) -> dict[str, float]:
        stmt = select(
            func.count(QueryRecord.id),
            func.coalesce(func.sum(QueryRecord.input_tokens), 0),
            func.coalesce(func.sum(QueryRecord.output_tokens), 0),
            func.coalesce(func.sum(QueryRecord.estimated_cost), 0.0),
        ).where(QueryRecord.user_id == user_id)
        count, in_tok, out_tok, cost = (await self.session.execute(stmt)).one()
        return {
            "query_count": int(count),
            "input_tokens": int(in_tok),
            "output_tokens": int(out_tok),
            "estimated_cost_usd": float(cost),
        }
