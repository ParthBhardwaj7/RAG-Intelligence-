"""Query route: grounded answers with citations."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from app.api.dependencies import enforce_rate_limit, get_container, get_current_user
from app.api.deps import ServiceContainer
from app.application.query_service import QueryService
from app.infrastructure.database.models import User
from app.schemas.query import QueryRequest, QueryResponse

router = APIRouter(tags=["query"])


@router.post(
    "/query",
    response_model=QueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask a question over your documents",
    description=(
        "Runs the RAG pipeline: hybrid retrieval over your ingested documents, "
        "LLM reranking, grounded generation, and citation validation. "
        "If `document_ids` is empty, all your READY documents are searched."
    ),
)
async def query_documents(
    payload: QueryRequest,
    request: Request,
    response: Response,
    user: User = Depends(get_current_user),
    container: ServiceContainer = Depends(get_container),
) -> QueryResponse:
    await enforce_rate_limit(request, user)
    service: QueryService = container.query_service  # type: ignore[assignment]

    from app.eval_hooks import is_eval_hooks_enabled, ALLOWED_LLM_MODELS, ALLOWED_EMBEDDING_MODELS, ALLOWED_CHUNK_STRATEGIES
    from app.eval_hooks.tracing import inject_langfuse_headers

    eval_enabled = is_eval_hooks_enabled()
    overrides = {}
    if eval_enabled:
        if payload.llm_model:
            if payload.llm_model not in ALLOWED_LLM_MODELS:
                raise HTTPException(status_code=400, detail=f"Disallowed llm_model '{payload.llm_model}'")
            overrides["llm_model"] = payload.llm_model
        if payload.embedding_model:
            if payload.embedding_model not in ALLOWED_EMBEDDING_MODELS:
                raise HTTPException(status_code=400, detail=f"Disallowed embedding_model '{payload.embedding_model}'")
            overrides["embedding_model"] = payload.embedding_model
        if payload.chunk_strategy:
            if payload.chunk_strategy not in ALLOWED_CHUNK_STRATEGIES:
                raise HTTPException(status_code=400, detail=f"Disallowed chunk_strategy '{payload.chunk_strategy}'")
            overrides["chunk_strategy"] = payload.chunk_strategy
        if payload.prompt_version:
            overrides["prompt_version"] = payload.prompt_version

    pipeline_res = await service.ask(
        user_id=user.id,
        query=payload.query,
        document_ids=payload.document_ids or None,
        top_k=payload.top_k,
        request_id=getattr(request.state, "request_id", None),
        strategy=payload.strategy,
        rerank=payload.rerank,
        eval_overrides=overrides if eval_enabled else None,
        include_debug=bool(payload.include_debug and eval_enabled),
    )
    from app.schemas.query import QueryMetadataModel, SourceCitationModel

    trace_id = pipeline_res.metadata.get("trace_id") if isinstance(pipeline_res.metadata, dict) else getattr(pipeline_res.metadata, "trace_id", None)
    if not trace_id:
        trace_id = getattr(pipeline_res, "trace_id", None)
    if eval_enabled and trace_id:
        inject_langfuse_headers(response, trace_id)

    debug_data = getattr(pipeline_res, "debug", None) if eval_enabled and payload.include_debug else None

    return QueryResponse(
        answer=pipeline_res.answer,
        sources=[SourceCitationModel.model_validate(s) for s in pipeline_res.sources],
        metadata=QueryMetadataModel.model_validate(pipeline_res.metadata),
        debug=debug_data,
    )
