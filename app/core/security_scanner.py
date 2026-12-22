"""Security scanner for uploaded documents.

Protects against:
1. Malicious PDF payloads (PDF bombs, excessive decompression, recursive streams).
2. Embedded execution actions (/Launch, /JavaScript, /SubmitForm).
3. Oversized / resource-exhaustion payloads.
4. Indirect prompt injection vectors.
"""

from __future__ import annotations

import re

import fitz

from app.core.exceptions import FileValidationError, UnsupportedDocumentError
from app.core.security import prompt_injection_score

_MALICIOUS_PDF_ACTIONS = [
    re.compile(rb"/Launch\b", re.IGNORECASE),
    re.compile(rb"/JavaScript\b", re.IGNORECASE),
    re.compile(rb"/JS\b", re.IGNORECASE),
    re.compile(rb"/SubmitForm\b", re.IGNORECASE),
    re.compile(rb"/ImportData\b", re.IGNORECASE),
]

_DECOMPRESSION_BOMB_PATTERNS = [
    re.compile(rb"/Filter\s*\[\s*(/FlateDecode\s*){3,}\]", re.IGNORECASE),
]


class SecurityScanner:
    """Validates files prior to queuing and deep ingestion."""

    def __init__(
        self,
        max_file_size: int = 50 * 1024 * 1024,  # 50MB
        max_page_limit: int = 1500,
        max_embedded_files: int = 10,
    ) -> None:
        self.max_file_size = max_file_size
        self.max_page_limit = max_page_limit
        self.max_embedded_files = max_embedded_files

    def scan_pdf_bytes(self, data: bytes) -> dict:
        """Scan raw PDF bytes for malicious structures and bombs.

        Raises:
            FileValidationError: If malicious or unsafe patterns are detected.
            UnsupportedDocumentError: If not a valid PDF.
        """
        if len(data) == 0:
            raise FileValidationError("Empty file", safe_detail="The uploaded file is empty.")

        if len(data) > self.max_file_size:
            raise FileValidationError(
                "File too large",
                safe_detail=f"File exceeds maximum allowed size of {self.max_file_size // (1024 * 1024)}MB.",
            )

        if not data.startswith(b"%PDF-"):
            raise UnsupportedDocumentError("Invalid PDF header", safe_detail="File is not a valid PDF.")

        # Check for nested decompression bomb signatures
        for pat in _DECOMPRESSION_BOMB_PATTERNS:
            if pat.search(data):
                raise FileValidationError(
                    "Potential decompression bomb detected",
                    safe_detail="File contains suspicious compression structures.",
                )

        # Check for active executable script actions in raw bytes
        for pat in _MALICIOUS_PDF_ACTIONS:
            if pat.search(data):
                raise FileValidationError(
                    "Executable or active scripts in PDF are blocked",
                    safe_detail="PDF contains active scripts or launch actions which are forbidden.",
                )

        # Check document page count & structure using PyMuPDF in safe mode
        try:
            doc = fitz.open(stream=data, filetype="pdf")
        except Exception as exc:
            raise FileValidationError("Corrupted PDF", safe_detail="The file cannot be read as a PDF.") from exc

        try:
            if doc.needs_pass:
                raise FileValidationError("Encrypted PDF", safe_detail="Encrypted PDFs are not permitted.")
            if doc.page_count > self.max_page_limit:
                raise FileValidationError(
                    "Too many pages",
                    safe_detail=f"Document exceeds maximum page limit of {self.max_page_limit}.",
                )

            # Check embedded file count
            if doc.embfile_count() > self.max_embedded_files:
                raise FileValidationError(
                    "Excessive embedded files",
                    safe_detail="Document contains too many embedded files.",
                )

            return {
                "safe": True,
                "page_count": doc.page_count,
                "is_encrypted": False,
            }
        finally:
            doc.close()

    @staticmethod
    def inspect_text_for_injection(text: str) -> dict:
        """Score and identify indirect prompt injection in extracted text."""
        score = prompt_injection_score(text)
        return {
            "flagged": score >= 0.5,
            "injection_score": score,
        }
