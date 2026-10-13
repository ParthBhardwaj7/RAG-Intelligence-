"""Query route: grounded answers with citations."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, status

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
    user: User = Depends(get_current_user),
    container: ServiceContainer = Depends(get_container),
) -> QueryResponse:
    await enforce_rate_limit(request, user)
    service: QueryService = container.query_service  # type: ignore[assignment]
    response = await service.ask(
        user_id=user.id,
        query=payload.query,
        document_ids=payload.document_ids or None,
        top_k=payload.top_k,
        request_id=getattr(request.state, "request_id", None),
    )
    from app.schemas.query import QueryMetadataModel, SourceCitationModel

    return QueryResponse(
        answer=response.answer,
        sources=[SourceCitationModel.model_validate(s) for s in response.sources],
        metadata=QueryMetadataModel.model_validate(response.metadata),
    )
