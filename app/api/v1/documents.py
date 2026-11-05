"""Document routes: upload, list, detail, status, delete, reindex."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Query, Request, UploadFile, status

from app.api.dependencies import enforce_rate_limit, get_container, get_current_user
from app.api.deps import ServiceContainer
from app.application.document_service import DocumentService
from app.core.exceptions import FileValidationError
from app.infrastructure.database.models import User
from app.schemas.common import ErrorResponse
from app.schemas.documents import (
    DeletionResponse,
    DocumentListResponse,
    DocumentResponse,
    DocumentStatusResponse,
    DocumentUploadResponse,
)

router = APIRouter(prefix="/documents", tags=["documents"])

_MAX_UPLOAD_BYTES_DOC = 50 * 1024 * 1024


def _document_service(container: ServiceContainer) -> DocumentService:
    return container.document_service  # type: ignore[return-value]


@router.post(
    "",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        415: {"model": ErrorResponse, "description": "Invalid or unsupported file"},
        409: {"model": ErrorResponse, "description": "Duplicate document"},
        413: {"model": ErrorResponse, "description": "File too large"},
    },
    summary="Upload a PDF for async ingestion",
)
async def upload_document(
    request: Request,
    file: Annotated[UploadFile, File(description="A PDF document (max 50 MB)")],
    user: User = Depends(get_current_user),
    container: ServiceContainer = Depends(get_container),
) -> DocumentUploadResponse:
    await enforce_rate_limit(request, user)
    if file.filename is None:
        raise FileValidationError("Missing filename", safe_detail="A filename is required.")
    content = await file.read()
    result = await _document_service(container).upload(
        user_id=user.id,
        filename=file.filename,
        content=content,
        content_type=file.content_type,
    )
    return DocumentUploadResponse(document_id=result.document_id, job_id=result.job_id, status=result.status)


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List your documents",
)
async def list_documents(
    status_filter: Annotated[str | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    user: User = Depends(get_current_user),
    container: ServiceContainer = Depends(get_container),
) -> DocumentListResponse:
    documents, total = await _document_service(container).list_for_user(
        user.id, status=status_filter, limit=limit, offset=offset
    )
    return DocumentListResponse(
        items=[DocumentResponse.from_model(d) for d in documents],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    responses={404: {"model": ErrorResponse, "description": "Not found"}},
    summary="Get document details",
)
async def get_document(
    document_id: str,
    user: User = Depends(get_current_user),
    container: ServiceContainer = Depends(get_container),
) -> DocumentResponse:
    document, _ = await _document_service(container).get_for_user(user.id, document_id)
    return DocumentResponse.from_model(document)


@router.get(
    "/{document_id}/status",
    response_model=DocumentStatusResponse,
    responses={404: {"model": ErrorResponse, "description": "Not found"}},
    summary="Get ingestion status",
)
async def get_document_status(
    document_id: str,
    user: User = Depends(get_current_user),
    container: ServiceContainer = Depends(get_container),
) -> DocumentStatusResponse:
    document, job = await _document_service(container).get_for_user(user.id, document_id)
    from app.schemas.documents import JobResponse

    return DocumentStatusResponse(
        document_id=document.public_id,
        status=document.status.value,
        page_count=document.page_count,
        chunk_count=document.chunk_count,
        error_message=document.error_message,
        job=None
        if job is None
        else JobResponse(
            job_id=job.public_id,
            status=job.status.value,
            attempts=job.attempts,
            error_message=job.error_message,
        ),
    )


@router.post(
    "/{document_id}/reindex",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    responses={404: {"model": ErrorResponse, "description": "Not found"}},
    summary="Re-index an existing document",
)
async def reindex_document(
    document_id: str,
    user: User = Depends(get_current_user),
    container: ServiceContainer = Depends(get_container),
) -> DocumentUploadResponse:
    result = await _document_service(container).reindex_document(user_id=user.id, document_id=document_id)
    return DocumentUploadResponse(document_id=result.document_id, job_id=result.job_id, status=result.status)


@router.delete(
    "/{document_id}",
    response_model=DeletionResponse,
    status_code=status.HTTP_200_OK,
    responses={404: {"model": ErrorResponse, "description": "Not found"}},
    summary="Delete a document and its index entries",
)
async def delete_document(
    document_id: str,
    user: User = Depends(get_current_user),
    container: ServiceContainer = Depends(get_container),
) -> DeletionResponse:
    await _document_service(container).delete_for_user(user.id, document_id)
    return DeletionResponse(document_id=document_id)
