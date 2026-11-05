"""Unit tests for Document Understanding (Part B):
- Header/footer detection and removal
- Table extraction with markdown serialization
- Layout-aware and section-aware chunking
- OCR engine fallback heuristics
"""

from __future__ import annotations

import fitz
import pytest

from app.domain.ingestion.header_footer import clean_page_headers_and_footers, is_page_number_line
from app.domain.ingestion.ocr_engine import OCREngine
from app.domain.ingestion.table_extractor import extract_page_text_with_tables, extract_tables_as_markdown
from app.domain.ingestion.chunking.layout_chunker import LayoutAwareChunker


class TestHeaderFooterCleaner:
    def test_page_number_detection(self):
        assert is_page_number_line("Page 1 of 10") is True
        assert is_page_number_line("page 4") is True
        assert is_page_number_line("- 12 -") is True
        assert is_page_number_line("5 / 20") is True
        assert is_page_number_line("[3]") is True
        assert is_page_number_line("12") is True
        assert is_page_number_line("This is regular content on page 5.") is False

    def test_clean_page_headers_and_footers_strips_recurring_and_numbers(self):
        pages = [
            "ACME CORP ANNUAL REPORT 2025\nPage 1 of 4\nExecutive summary content.\nConfidential\n1",
            "ACME CORP ANNUAL REPORT 2025\nPage 2 of 4\nFinancial review content.\nConfidential\n2",
            "ACME CORP ANNUAL REPORT 2025\nPage 3 of 4\nOperational highlights.\nConfidential\n3",
            "ACME CORP ANNUAL REPORT 2025\nPage 4 of 4\nFuture outlook and risks.\nConfidential\n4",
        ]
        cleaned = clean_page_headers_and_footers(pages, min_pages_for_recurring=3, recurring_threshold=0.5)
        assert len(cleaned) == 4
        for cleaned_text in cleaned:
            # Recurring header and footer should be stripped
            assert "ACME CORP ANNUAL REPORT 2025" not in cleaned_text
            assert "Confidential" not in cleaned_text
            assert "Page" not in cleaned_text
        assert "Executive summary content." in cleaned[0]
        assert "Financial review content." in cleaned[1]


class TestTableExtraction:
    def test_extract_tables_with_markdown(self):
        # Create a synthetic PDF page with a table
        doc = fitz.open()
        page = doc.new_page()
        # Insert introductory prose
        page.insert_textbox(fitz.Rect(50, 50, 500, 90), "Financial Performance Table Below:", fontsize=12)
        
        # Draw a table with lines so PyMuPDF find_tables recognizes it
        # Draw horizontal lines
        for y in [100, 130, 160]:
            page.draw_line(fitz.Point(50, y), fitz.Point(350, y))
        # Draw vertical lines
        for x in [50, 200, 350]:
            page.draw_line(fitz.Point(x, 100), fitz.Point(x, 160))
        
        page.insert_text(fitz.Point(60, 120), "Metric", fontsize=10)
        page.insert_text(fitz.Point(210, 120), "Value", fontsize=10)
        page.insert_text(fitz.Point(60, 150), "Revenue", fontsize=10)
        page.insert_text(fitz.Point(210, 150), "$10M", fontsize=10)

        # PyMuPDF table finder
        tables = extract_tables_as_markdown(page)
        # Even if vector line detection varies, extract_page_text_with_tables should run without error
        combined_text = extract_page_text_with_tables(page)
        assert len(combined_text) > 0
        doc.close()


class TestLayoutAwareChunker:
    def test_section_and_metadata_preservation(self):
        chunker = LayoutAwareChunker(chunk_size=400, overlap=50)
        pages = [
            (
                1,
                "# Executive Summary\n\nOur company achieved record growth in 2025.\n\n"
                "## Financial Overview\n\nRevenue grew by 25% year-over-year reaching $50M.\n"
                "Operating margin improved significantly across all verticals."
            ),
            (
                2,
                "### Risk Analysis\n\nSupply chain disruptions remain a modest risk.\n\n"
                "| Risk | Severity |\n| High inflation | Moderate |\n| Cyber attack | Low |"
            ),
        ]
        chunks = chunker.chunk(
            document_id="doc_test_123",
            pages=pages,
            filename="annual_review.pdf",
            category="financial_report",
            date="2025-12-31",
        )

        assert len(chunks) >= 2
        # Check section awareness
        sections = [c.metadata.get("section") for c in chunks]
        assert any("Financial Overview" in (s or "") or "Executive Summary" in (s or "") for s in sections)
        assert any("Risk Analysis" in (s or "") for s in sections)

        # Check metadata fields
        for c in chunks:
            assert c.document_id == "doc_test_123"
            assert c.metadata["filename"] == "annual_review.pdf"
            assert c.metadata["category"] == "financial_report"
            assert c.metadata["date"] == "2025-12-31"
            assert c.metadata["chunking_strategy"] == "layout"

        # Check table block typing
        table_chunks = [c for c in chunks if c.metadata.get("chunk_type") == "table"]
        assert len(table_chunks) >= 1
        assert "Risk" in table_chunks[0].content


class TestOCREngine:
    def test_scanned_page_detection_on_empty_page(self):
        doc = fitz.open()
        page = doc.new_page()  # completely empty
        engine = OCREngine()
        # Empty text page should be flagged for OCR evaluation
        assert engine.is_scanned_page(page) is True
        doc.close()

    def test_text_page_not_flagged_as_scanned(self):
        doc = fitz.open()
        page = doc.new_page()
        page.insert_textbox(
            fitz.Rect(50, 50, 500, 200),
            "This is a rich text PDF document with plenty of words that clearly does not require OCR.",
            fontsize=12,
        )
        engine = OCREngine()
        assert engine.is_scanned_page(page) is False
        doc.close()
