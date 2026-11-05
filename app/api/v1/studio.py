"""Studio routes: summaries, activity, usage, settings, retrieval inspection, evaluation."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel

from app.api.dependencies import enforce_rate_limit, get_container, get_current_user
from app.api.deps import ServiceContainer
from app.application.query_service import QueryService
from app.application.studio_service import StudioService
from app.infrastructure.database.models import User
from app.schemas.query import QueryRequest

router = APIRouter(tags=["studio"])
_RUNS = Path("evaluation/reports/studio_runs")


class InspectResponse(BaseModel):
    metadata: dict[str, Any]
    stages: dict[str, list[dict[str, Any]]]


class EvaluationRunRequest(BaseModel):
    mode: Literal["offline", "live"] = "offline"


def _studio(container: ServiceContainer) -> StudioService:
    return StudioService(container)


@router.get("/studio/summary")
async def studio_summary(
    user: User = Depends(get_current_user),
    container: ServiceContainer = Depends(get_container),
) -> dict[str, Any]:
    return await _studio(container).summary(user.id)


@router.get("/documents/{document_id}/chunks")
async def document_chunks(
    document_id: str,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    user: User = Depends(get_current_user),
    container: ServiceContainer = Depends(get_container),
) -> dict[str, Any]:
    return await _studio(container).chunks(user.id, document_id, limit=limit, offset=offset)


@router.get("/documents/{document_id}/jobs")
async def document_jobs(
    document_id: str,
    user: User = Depends(get_current_user),
    container: ServiceContainer = Depends(get_container),
) -> dict[str, Any]:
    return await _studio(container).jobs(user.id, document_id)


@router.get("/activity/queries")
async def activity_queries(
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    user: User = Depends(get_current_user),
    container: ServiceContainer = Depends(get_container),
) -> dict[str, Any]:
    return await _studio(container).queries(user.id, limit=limit, offset=offset)


@router.get("/activity/queries/{query_id}")
async def activity_query_detail(
    query_id: str,
    user: User = Depends(get_current_user),
    container: ServiceContainer = Depends(get_container),
) -> dict[str, Any]:
    return await _studio(container).query_detail(user.id, query_id)


@router.post("/query/inspect", response_model=InspectResponse)
async def inspect_query(
    payload: QueryRequest,
    request: Request,
    user: User = Depends(get_current_user),
    container: ServiceContainer = Depends(get_container),
) -> InspectResponse:
    await enforce_rate_limit(request, user)
    service: QueryService = container.query_service
    response = await service.inspect(
        user_id=user.id,
        query=payload.query,
        document_ids=payload.document_ids or None,
        top_k=payload.top_k,
        strategy=payload.strategy,
        rerank=payload.rerank,
    )
    return InspectResponse(metadata=response.metadata, stages=response.stages or {})


@router.get("/usage")
async def usage(
    user: User = Depends(get_current_user),
    container: ServiceContainer = Depends(get_container),
) -> dict[str, Any]:
    return await _studio(container).usage(user.id)


@router.get("/settings")
async def settings_view(
    user: User = Depends(get_current_user),
    container: ServiceContainer = Depends(get_container),
) -> dict[str, Any]:
    del user
    return _studio(container).settings_view()


@router.get("/evaluation/reports")
async def evaluation_reports(
    user: User = Depends(get_current_user),
    container: ServiceContainer = Depends(get_container),
) -> dict[str, Any]:
    del user
    return _studio(container).list_reports()


@router.get("/evaluation/reports/{name:path}")
async def evaluation_report(
    name: str,
    user: User = Depends(get_current_user),
) -> dict[str, Any]:
    del user
    root = Path("evaluation/reports").resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        from app.core.exceptions import NotFoundError

        raise NotFoundError("Report not found", safe_detail="Unknown evaluation report")
    import json

    return json.loads(path.read_text(encoding="utf-8"))


@router.post("/evaluation/runs")
async def evaluation_run(
    payload: EvaluationRunRequest,
    user: User = Depends(get_current_user),
    container: ServiceContainer = Depends(get_container),
) -> dict[str, Any]:
    del user
    mode = payload.mode
    if mode == "live" and container.llm.model_name == "fake-llm":
        from app.core.exceptions import ValidationError

        raise ValidationError(
            "Live evaluation needs a configured chat provider",
            safe_detail="Set GROQ_API_KEY or OPENAI_API_KEY and restart. Offline evaluation is available.",
        )
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    _RUNS.mkdir(parents=True, exist_ok=True)
    retrieval_path = _RUNS / f"{stamp}_{mode}_retrieval.json"
    generation_path = _RUNS / f"{stamp}_{mode}_generation.json"
    dataset = Path("evaluation/dataset/rag_eval_dataset.json")

    def _run() -> dict[str, Any]:
        from evaluation.runners.generation_eval import run as run_generation
        from evaluation.runners.retrieval_eval import run as run_retrieval

        retrieval = asyncio.run(run_retrieval(dataset, retrieval_path))
        generation = asyncio.run(run_generation(dataset, generation_path))
        return {
            "mode": mode,
            "retrieval_report": retrieval_path.relative_to(Path("evaluation/reports")).as_posix(),
            "generation_report": generation_path.relative_to(Path("evaluation/reports")).as_posix(),
            "provider": generation.get("provider"),
            "embedding_provider": retrieval.get("provider"),
            "citation_precision": generation.get("citation_precision"),
            "faithfulness": generation.get("faithfulness"),
        }

    # Retrieval and generation runners are async and open their own loops.
    result = await asyncio.to_thread(_run)
    result["llm_model"] = container.llm.model_name
    result["note"] = (
        "Offline run uses deterministic embeddings and the extractive stub."
        if mode == "offline"
        else "Live run uses the process chat provider. Retrieval stays on the runner index."
    )
    return result
