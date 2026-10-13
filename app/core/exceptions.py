"""Domain exceptions with stable error codes surfaced through the API."""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    """Base class for all domain/application errors.

    `code` is a stable machine-readable identifier; `status_code` is the HTTP
    status the API layer should map it to. Internal detail is never leaked to
    clients unless `safe_detail` is provided.
    """

    status_code: int = 500
    code: str = "internal_error"

    def __init__(
        self, message: str = "", *, safe_detail: str | None = None, details: dict[str, Any] | None = None
    ) -> None:
        self.message = message or self.__class__.__name__
        self.safe_detail = safe_detail
        self.details = details or {}
        super().__init__(self.message)

    def to_public_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"error": {"code": self.code, "message": self.safe_detail or self.message}}
        if self.details:
            payload["error"]["details"] = self.details
        return payload


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class AlreadyExistsError(AppError):
    status_code = 409
    code = "already_exists"


class ValidationError(AppError):
    status_code = 422
    code = "validation_error"


class AuthenticationError(AppError):
    status_code = 401
    code = "authentication_failed"


class AuthorizationError(AppError):
    status_code = 403
    code = "forbidden"


class RateLimitExceededError(AppError):
    status_code = 429
    code = "rate_limit_exceeded"


class FileValidationError(AppError):
    status_code = 415
    code = "invalid_file"


class StorageError(AppError):
    status_code = 502
    code = "storage_error"


class QueueError(AppError):
    status_code = 503
    code = "queue_unavailable"


class IngestionError(AppError):
    status_code = 500
    code = "ingestion_failed"


class UnsupportedDocumentError(IngestionError):
    code = "unsupported_document"


class PDFParseError(IngestionError):
    code = "pdf_parse_failed"


class EncryptedPDFError(PDFParseError):
    code = "pdf_encrypted"


class LLMError(AppError):
    status_code = 502
    code = "llm_error"


class LLMTimeoutError(LLMError):
    code = "llm_timeout"


class EmbeddingError(AppError):
    status_code = 502
    code = "embedding_error"


class VectorStoreError(AppError):
    status_code = 502
    code = "vector_store_error"


class ServiceUnavailableError(AppError):
    status_code = 503
    code = "service_unavailable"
