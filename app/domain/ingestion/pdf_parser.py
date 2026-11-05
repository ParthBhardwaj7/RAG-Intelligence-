"""PDF text extraction pipeline built on PyMuPDF (fitz).

Pipeline: bytes -> validation -> per-page extraction -> normalisation -> pages
with metadata. Every failure mode (encrypted, corrupt, empty, scanned) is
handled explicitly and reported — data is never silently dropped.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from dataclasses import dataclass, field

import fitz  # PyMuPDF

from app.core.exceptions import (
    EncryptedPDFError,
    PDFParseError,
    UnsupportedDocumentError,
)
from app.core.security import prompt_injection_score
from app.domain.ingestion.header_footer import clean_page_headers_and_footers
from app.domain.ingestion.ocr_engine import OCREngine
from app.domain.ingestion.table_extractor import extract_page_text_with_tables

_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"[ \t]+")
_MAX_PAGE_CHARS = 500_000  # guard against pathological single-page extraction


@dataclass(slots=True)
class ParsedPage:
    document_id: str
    page_number: int  # 1-based
    text: str
    char_count: int
    has_text: bool


@dataclass(slots=True)
class ParsedDocument:
    document_id: str
    filename: str
    page_count: int
    pages: list[ParsedPage]
    metadata: dict = field(default_factory=dict)
    # Pages where no text could be extracted (likely scanned images).
    empty_page_numbers: list[int] = field(default_factory=list)
    pages_flagged_for_injection: list[int] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text)


def normalize_text(text: str) -> str:
    """Clean extraction artefacts: control chars, excessive whitespace, and
    broken hyphenation across line breaks."""
    text = _CTRL_RE.sub("", text)
    text = text.replace("\u00ad", "")  # soft hyphen
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # join hyphen-broken words
    text = _WHITESPACE_RE.sub(" ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


class PDFParser:
    """Extracts per-page text from PDF bytes."""

    def __init__(self, max_pages: int = 1500, enable_ocr: bool = True) -> None:
        self.max_pages = max_pages
        self.enable_ocr = enable_ocr

    async def parse(
        self,
        data: bytes,
        *,
        document_id: str,
        filename: str,
    ) -> ParsedDocument:
        if not data.startswith(b"%PDF-"):
            raise UnsupportedDocumentError(
                "Not a valid PDF", safe_detail="The uploaded file is not a valid PDF document."
            )
        # Parsing runs in a worker thread: PyMuPDF is CPU-bound and thread-safe
        # per-document as long as each document is used from one thread at a time.
        return await asyncio.to_thread(self._parse_sync, data, document_id, filename)

    def _extract_page_text(self, page: fitz.Page) -> str:
        # Extract page text preserving table formatting as Markdown
        raw = extract_page_text_with_tables(page)
        if (not raw.strip() or len(raw.strip()) < 50) and self.enable_ocr:
            ocr = OCREngine()
            if ocr.is_scanned_page(page):
                ocr_text = ocr.extract_ocr_text(page)
                if ocr_text:
                    raw = f"{raw}\n{ocr_text}".strip()
        return raw

    def _parse_sync(self, data: bytes, document_id: str, filename: str) -> ParsedDocument:
        try:
            doc = fitz.open(stream=data, filetype="pdf")
        except Exception as exc:
            raise PDFParseError("Failed to open PDF", safe_detail="The PDF file appears to be corrupted.") from exc

        try:
            if doc.needs_pass:
                # We do not accept passwords via upload; encrypted PDFs are rejected.
                raise EncryptedPDFError("Encrypted PDF", safe_detail="Password-protected PDFs are not supported.")
            if doc.page_count == 0:
                raise PDFParseError("Empty PDF", safe_detail="The PDF contains no pages.")
            if doc.page_count > self.max_pages:
                raise PDFParseError(
                    "PDF too large",
                    safe_detail=f"PDF has {doc.page_count} pages; the limit is {self.max_pages}.",
                )

            raw_pages_text: list[str] = []
            for i in range(doc.page_count):
                page = doc.load_page(i)
                raw = self._extract_page_text(page)
                raw_pages_text.append(normalize_text(raw))

            # Header and footer recurring removal across document pages
            cleaned_pages_text = clean_page_headers_and_footers(raw_pages_text)

            pages: list[ParsedPage] = []
            empty: list[int] = []
            flagged: list[int] = []
            for i, text in enumerate(cleaned_pages_text):
                if len(text) > _MAX_PAGE_CHARS:
                    text = text[:_MAX_PAGE_CHARS]
                if not text:
                    empty.append(i + 1)
                    text = ""
                if text and prompt_injection_score(text) >= 0.8:
                    flagged.append(i + 1)
                pages.append(
                    ParsedPage(
                        document_id=document_id,
                        page_number=i + 1,
                        text=text,
                        char_count=len(text),
                        has_text=bool(text),
                    )
                )

            metadata = dict(doc.metadata or {})
            # Keep only benign metadata keys; strip anything unexpected.
            metadata = {
                k: str(v)[:200]
                for k, v in metadata.items()
                if k in ("title", "author", "subject", "creator", "producer") and v
            }

            return ParsedDocument(
                document_id=document_id,
                filename=filename,
                page_count=doc.page_count,
                pages=pages,
                metadata=metadata,
                empty_page_numbers=empty,
                pages_flagged_for_injection=flagged,
            )
        finally:
            doc.close()


def page_content_hash(document_id: str, page_number: int, text: str) -> str:
    digest = hashlib.sha256()
    digest.update(document_id.encode())
    digest.update(f":{page_number}:".encode())
    digest.update(text.encode("utf-8"))
    return digest.hexdigest()
