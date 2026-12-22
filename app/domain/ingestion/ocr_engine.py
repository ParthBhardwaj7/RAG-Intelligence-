"""OCR fallback engine for scanned and image-only PDF pages.

Integrates PyMuPDF OCR (Tesseract bindings) and optional external OCR engines.
Safely falls back if OCR binaries are missing without crashing ingestion.
"""

from __future__ import annotations

import fitz
import structlog

logger = structlog.stdlib.get_logger("ingestion.ocr")


class OCREngine:
    """Handles text extraction for scanned or low-text PDF pages."""

    def __init__(self, language: str = "eng", dpi: int = 150) -> None:
        self.language = language
        self.dpi = dpi

    def is_scanned_page(self, page: fitz.Page, min_char_threshold: int = 50) -> bool:
        """Heuristic to check if a page is likely scanned/an image."""
        text = page.get_text("text") or ""
        char_count = len(text.strip())
        if char_count >= min_char_threshold:
            return False

        # If char count is very low, check for embedded images
        image_list = page.get_images()
        return len(image_list) > 0 or char_count == 0

    def extract_ocr_text(self, page: fitz.Page) -> str:
        """Attempt OCR extraction on the page."""
        try:
            # PyMuPDF built-in OCR integration using Tesseract
            tp = page.get_textpage_ocr(language=self.language, dpi=self.dpi)
            ocr_text = tp.extractText() or ""
            if ocr_text.strip():
                return ocr_text.strip()
        except Exception as exc:
            logger.debug("PyMuPDF OCR extraction skipped or unavailable", error=str(exc))

        # Secondary fallback: if pytesseract is installed in environment
        try:
            import io

            import pytesseract
            from PIL import Image

            pix = page.get_pixmap(dpi=self.dpi)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            return pytesseract.image_to_string(img, lang=self.language).strip()
        except Exception:
            pass

        return ""
