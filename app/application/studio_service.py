"""Read models for the studio UI.

All queries are scoped to the authenticated user. Responses are built from
persisted rows and live dependency checks — nothing here invents metrics.
"""

from __future__ import annotations

import json
import statistics
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.api.deps import ServiceContainer
from app.core.exceptions import NotFoundError
from app.infrastructure.database.models import Document, QueryRecord
from app.infrastructure.database.repositories.chunk_repository import ChunkRepository
from app.infrastructure.database.repositories.document_repository import DocumentRepository
from app.infrastructure.database.repositories.ingestion_job_repository import IngestionJobRepository
from app.infrastructure.database.repositories.query_repository import QueryRepository
from app.infrastructure.embeddings.factory import resolve_embedding_choice, resolve_llm_choice

_PROCESSING = {"UPLOADED", "PROCESSING", "CHUNKING", "EMBEDDING", "INDEXING", "RETRYING"}
_REPORTS = Path("evaluation/reports")


class StudioService:
    def __init__(self, container: ServiceContainer) -> None:
        self.container = container

    async def summary(self, user_id: uuid.UUID) -> dict[str, Any]:
        async with self.container.session_factory() as session:
            counts = await DocumentRepository(session).counts_by_status(user_id)
            documents, _total = await DocumentRepository(session).list_for_user(user_id, limit=8, offset=0)
            queries = await QueryRepository(session).recent_for_user(user_id, limit=200)

        total_docs = sum(counts.values())
        ready = counts.get("READY", 0)
        failed = counts.get("FAILED", 0)
        processing = sum(counts.get(name, 0) for name in _PROCESSING)
        query_count = len(queries)
        hits = sum(1 for row in queries if row.cache_hit)
        latencies = [float(row.latency_ms) for row in queries]
        input_tokens = sum(int(row.input_tokens) for row in queries)
        output_tokens = sum(int(row.output_tokens) for row in queries)
        cost = sum(float(row.estimated_cost) for row in queries)
        checks = await self._dependency_checks()
        queue_depth = await self._queue_depth()
        return {
            "documents": {
                "total": total_docs,
                "ready": ready,
                "processing": processing,
                "failed": failed,
                "by_status": counts,
            },
            "queries": {
                "total": query_count,
                "cache_hit_rate": (hits / query_count) if query_count else 0.0,
                "cache_hits": hits,
                "cache_misses": query_count - hits,
                "avg_latency_ms": statistics.fmean(latencies) if latencies else None,
                "p95_latency_ms": _percentile(latencies, 95),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "estimated_cost_usd": round(cost, 6),
                "scope": "recent_200",
            },
            "queue_depth": queue_depth,
            "dependencies": checks,
            "worker": await self._worker_status(),
            "recent_documents": [
                {
                    "document_id": doc.public_id,
                    "filename": doc.filename,
                    "status": doc.status.value,
                    "updated_at": doc.updated_at.isoformat(),
                }
                for doc in documents
            ],
            "recent_queries": [_query_brief(row) for row in queries[:12]],
            "latency_series": [
                {"at": row.created_at.isoformat(), "latency_ms": row.latency_ms, "cache_hit": row.cache_hit}
                for row in reversed(queries[:40])
            ],
        }

    async def chunks(self, user_id: uuid.UUID, document_id: str, *, limit: int, offset: int) -> dict[str, Any]:
        document = await self._owned_document(user_id, document_id)
        async with self.container.session_factory() as session:
            rows, total = await ChunkRepository(session).list_page(document.id, limit=limit, offset=offset)
        return {
            "document_id": document.public_id,
            "total": total,
            "limit": limit,
            "offset": offset,
            "items": [
                {
                    "chunk_id": chunk.public_id,
                    "chunk_index": chunk.chunk_index,
                    "page": chunk.page_number,
                    "content_hash": chunk.content_hash,
                    "vector_id": chunk.vector_id,
                    "text": chunk.content,
                }
                for chunk in rows
            ],
        }

    async def jobs(self, user_id: uuid.UUID, document_id: str) -> dict[str, Any]:
        document = await self._owned_document(user_id, document_id)
        async with self.container.session_factory() as session:
            jobs = await IngestionJobRepository(session).list_for_document(document.id)
        return {
            "document_id": document.public_id,
            "status": document.status.value,
            "items": [
                {
                    "job_id": job.public_id,
                    "status": job.status.value,
                    "attempts": job.attempts,
                    "max_attempts": job.max_attempts,
                    "error_message": job.error_message,
                    "stage_timings": job.stage_timings or {},
                    "created_at": job.created_at.isoformat(),
                    "started_at": job.started_at.isoformat() if job.started_at else None,
                    "completed_at": job.completed_at.isoformat() if job.completed_at else None,
                }
                for job in jobs
            ],
        }

    async def queries(self, user_id: uuid.UUID, *, limit: int, offset: int) -> dict[str, Any]:
        async with self.container.session_factory() as session:
            rows, total = await QueryRepository(session).list_for_user(user_id, limit=limit, offset=offset)
        return {"total": total, "limit": limit, "offset": offset, "items": [_query_brief(row) for row in rows]}

    async def query_detail(self, user_id: uuid.UUID, query_id: str) -> dict[str, Any]:
        raw = query_id.removeprefix("qry_")
        try:
            parsed = uuid.UUID(hex=raw)
        except ValueError as exc:
            raise NotFoundError("Query not found", safe_detail="Unknown query id") from exc
        async with self.container.session_factory() as session:
            row = await QueryRepository(session).get_for_user(parsed, user_id)
        if row is None:
            raise NotFoundError("Query not found", safe_detail="Unknown query id")
        brief = _query_brief(row)
        brief["answer"] = row.answer
        brief["request_id"] = row.request_id
        return brief

    async def usage(self, user_id: uuid.UUID) -> dict[str, Any]:
        async with self.container.session_factory() as session:
            repo = QueryRepository(session)
            summary = await repo.usage_summary(user_id)
            by_model = await repo.usage_by_model(user_id)
            recent = await repo.recent_for_user(user_id, limit=500)
        hits = [row for row in recent if row.cache_hit]
        misses = [row for row in recent if not row.cache_hit]
        count = int(summary["query_count"])
        cost = float(summary["estimated_cost_usd"])
        choice = resolve_llm_choice(self.container.settings)
        offline = choice == "offline"
        return {
            "query_count": count,
            "input_tokens": int(summary["input_tokens"]),
            "output_tokens": int(summary["output_tokens"]),
            "estimated_cost_usd": round(cost, 6),
            "average_cost_per_query_usd": round(cost / count, 6) if count else 0.0,
            "cache_hit_count": len(hits),
            "cache_miss_count": len(misses),
            "cache_hit_estimated_cost_usd": round(sum(float(row.estimated_cost) for row in hits), 6),
            "cache_miss_estimated_cost_usd": round(sum(float(row.estimated_cost) for row in misses), 6),
            "by_model": by_model,
            "series": _daily_series(recent),
            "provider_mode": choice,
            "cost_is_estimate": True,
            "actual_provider_spend_usd": 0.0 if offline else None,
            "note": (
                "Offline stub mode records no provider spend. Figures are estimates from the configured price table."
                if offline
                else "Costs are estimates from recorded token counts and the configured price table, not invoices."
            ),
        }

    def settings_view(self) -> dict[str, Any]:
        settings = self.container.settings
        llm_choice = resolve_llm_choice(settings)
        model_name = self.container.embedding_provider.model_name
        if model_name.startswith("fastembed:"):
            embedding_label = "local"
        elif model_name.startswith("deterministic"):
            embedding_label = "deterministic"
        else:
            embedding_label = resolve_embedding_choice(settings)
        return {
            "environment": settings.app.environment,
            "llm_provider": llm_choice,
            "llm_model": self.container.llm.model_name,
            "embedding_provider": embedding_label,
            "embedding_model": self.container.embedding_provider.model_name,
            "embedding_dimensions": int(getattr(self.container.embedding_provider, "dimensions", 0) or 0),
            "retrieval": {
                "strategy": settings.retrieval.strategy,
                "rerank_enabled": settings.retrieval.enable_reranker,
                "default_top_k": settings.retrieval.default_top_k,
                "max_top_k": settings.retrieval.max_top_k,
                "rerank_candidate_count": settings.retrieval.rerank_candidate_count,
                "final_context_count": settings.retrieval.final_context_count,
                "dense_weight": settings.retrieval.dense_weight,
                "keyword_weight": settings.retrieval.keyword_weight,
            },
            "ingest": {
                "chunk_size": settings.ingest.chunk_size,
                "chunk_overlap": settings.ingest.chunk_overlap,
                "chunking_strategy": settings.ingest.chunking_strategy,
                "max_file_size_bytes": settings.ingest.max_file_size_bytes,
                "max_attempts": settings.ingest.job_max_attempts,
            },
            "cache": {
                "enabled": settings.cache.query_cache_enabled,
                "ttl_seconds": settings.cache.query_cache_ttl_seconds,
                "version": settings.cache.cache_version,
            },
            "rate_limit": {
                "enabled": settings.rate_limit.enabled,
                "requests_per_minute": settings.rate_limit.requests_per_minute,
                "query_requests_per_minute": settings.rate_limit.query_requests_per_minute,
                "upload_requests_per_minute": settings.rate_limit.upload_requests_per_minute,
            },
            "langfuse_configured": bool(
                settings.langfuse.public_key and settings.langfuse.secret_key and settings.langfuse.enabled
            ),
            "storage_backend": settings.storage.backend,
            "mutable": False,
            "note": (
                "These values come from environment variables and apply after a process restart. "
                "Secrets are not returned."
            ),
        }

    def list_reports(self) -> dict[str, Any]:
        reports = []
        if _REPORTS.exists():
            for path in sorted(_REPORTS.rglob("*.json")):
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                reports.append(
                    {
                        "name": path.relative_to(_REPORTS).as_posix(),
                        "dataset": payload.get("dataset"),
                        "provider": payload.get("provider"),
                        "keys": sorted(payload.keys()),
                    }
                )
        dataset_path = Path("evaluation/dataset/rag_eval_dataset.json")
        dataset_name = None
        question_count = 0
        if dataset_path.exists():
            try:
                dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
                dataset_name = dataset.get("name")
                question_count = len(dataset.get("questions", []))
            except (OSError, json.JSONDecodeError):
                pass
        return {
            "dataset": dataset_name,
            "question_count": question_count,
            "reports": reports,
            "modes": ["offline", "live"],
        }

    async def readiness(self) -> dict[str, Any]:
        checks = await self._dependency_checks()
        status_value = "ready" if all(checks.values()) else "degraded"
        return {
            "status": status_value,
            "checks": checks,
            "worker": await self._worker_status(),
            "queue_depth": await self._queue_depth(),
            "langfuse_configured": bool(
                self.container.settings.langfuse.public_key and self.container.settings.langfuse.secret_key
            ),
            "storage_backend": self.container.settings.storage.backend,
        }

    async def _owned_document(self, user_id: uuid.UUID, document_id: str) -> Document:
        from app.application.document_service import DocumentService

        service: DocumentService = self.container.document_service
        document, _job = await service.get_for_user(user_id, document_id)
        return document

    async def _dependency_checks(self) -> dict[str, bool]:
        checks: dict[str, bool] = {}
        try:
            from sqlalchemy import text

            async with self.container.session_factory() as session:
                await session.execute(text("SELECT 1"))
            checks["postgres"] = True
        except Exception:
            checks["postgres"] = False
        if self.container.redis is not None:
            try:
                await self.container.redis.ping()
                checks["redis"] = True
            except Exception:
                checks["redis"] = False
        else:
            checks["redis"] = False
        try:
            checks["chroma"] = await self.container.vector_store.health_check()
        except Exception:
            checks["chroma"] = False
        try:
            checks["storage"] = await self.container.storage.health_check()
        except Exception:
            checks["storage"] = False
        return checks

    async def _queue_depth(self) -> int | None:
        try:
            return int(await self.container.queue.depth())
        except Exception:
            return None

    async def _worker_status(self) -> dict[str, Any]:
        redis = self.container.redis
        if redis is None:
            return {"alive": False, "consumer": None, "age_seconds": None}
        try:
            raw = await redis.get("worker:heartbeat")
        except Exception:
            return {"alive": False, "consumer": None, "age_seconds": None}
        if not raw:
            return {"alive": False, "consumer": None, "age_seconds": None}
        try:
            payload = json.loads(raw)
            age = max(0.0, datetime.now(UTC).timestamp() - float(payload.get("ts", 0)))
        except (TypeError, ValueError, json.JSONDecodeError):
            return {"alive": False, "consumer": None, "age_seconds": None}
        return {"alive": age < 30, "consumer": payload.get("consumer"), "age_seconds": round(age, 1)}


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((pct / 100) * (len(ordered) - 1))))
    return round(ordered[index], 2)


def _query_brief(row: QueryRecord) -> dict[str, Any]:
    return {
        "query_id": f"qry_{row.id.hex}",
        "query": row.query_text,
        "document_ids": row.document_ids or [],
        "latency_ms": row.latency_ms,
        "input_tokens": row.input_tokens,
        "output_tokens": row.output_tokens,
        "estimated_cost_usd": row.estimated_cost,
        "model": row.model,
        "retrieval_count": row.retrieval_count,
        "reranked_count": row.reranked_count,
        "cache_hit": row.cache_hit,
        "trace_id": row.trace_id,
        "created_at": row.created_at.isoformat(),
    }


def _daily_series(rows: list[QueryRecord]) -> list[dict[str, Any]]:
    buckets: dict[str, dict[str, float]] = {}
    for row in rows:
        day = row.created_at.date().isoformat()
        bucket = buckets.setdefault(
            day,
            {"queries": 0, "estimated_cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0},
        )
        bucket["queries"] += 1
        bucket["estimated_cost_usd"] += float(row.estimated_cost)
        bucket["input_tokens"] += int(row.input_tokens)
        bucket["output_tokens"] += int(row.output_tokens)
    return [
        {"date": day, **{key: (round(value, 6) if isinstance(value, float) else value) for key, value in data.items()}}
        for day, data in sorted(buckets.items())
    ]
