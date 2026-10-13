"""Document API schemas."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from app.infrastructure.database.models import Document


class DocumentUploadResponse(BaseModel):
    document_id: str
    job_id: str
    status: str


class DocumentResponse(BaseModel):
    document_id: str
    filename: str
    file_size: int
    mime_type: str
    page_count: int | None
    chunk_count: int
    status: str
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_model(cls, document: Document) -> DocumentResponse:
        return cls(
            document_id=document.public_id,
            filename=document.filename,
            file_size=document.file_size,
            mime_type=document.mime_type,
            page_count=document.page_count,
            chunk_count=document.chunk_count,
            status=document.status.value,
            error_message=document.error_message,
            created_at=document.created_at,
            updated_at=document.updated_at,
        )


class JobResponse(BaseModel):
    job_id: str
    status: str
    attempts: int
    error_message: str | None = None


class DocumentStatusResponse(BaseModel):
    document_id: str
    status: str
    page_count: int | None = None
    chunk_count: int = 0
    error_message: str | None = None
    job: JobResponse | None = None


class DocumentListResponse(BaseModel):
    items: list[DocumentResponse]
    total: int
    limit: int
    offset: int


class DeletionResponse(BaseModel):
    document_id: str
    deleted: bool = Field(default=True)
