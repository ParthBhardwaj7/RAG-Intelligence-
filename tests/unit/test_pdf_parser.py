"""Unit tests: PDF parser, text normalisation, failure handling."""

from __future__ import annotations

import pathlib

import fitz
import pytest

from app.core.exceptions import (
    EncryptedPDFError,
    PDFParseError,
    UnsupportedDocumentError,
)
from app.domain.ingestion.pdf_parser import (
    PDFParser,
    normalize_text,
)


@pytest.fixture()
def parser():
    return PDFParser(max_pages=100)


def _build_pdf(tmp_path, pages: list[str], *, encrypt: bool = False) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(72, 72, 540, 760), text, fontsize=11)
    if encrypt:
        doc.save(tmp_path, encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="secret", owner_pw="secret")
    else:
        doc.save(tmp_path)
    doc.close()
    with open(tmp_path, "rb") as f:
        return f.read()


class TestNormalisation:
    def test_strips_control_characters(self):
        assert normalize_text("a\x00b\x1fc") == "abc"

    def test_collapses_whitespace(self):
        assert normalize_text("a   b\t\tc") == "a b c"

    def test_joins_hyphenated_words(self):
        assert normalize_text("docu-\nmentation") == "documentation"

    def test_empty(self):
        assert normalize_text("") == ""


class TestPDFParser:
    async def test_extracts_pages(self, parser, tmp_path):
        data = _build_pdf(
            str(tmp_path / "a.pdf"), ["Revenue was 4.2 billion dollars in 2025.", "The second page discusses margins."]
        )
        parsed = await parser.parse(data, document_id="doc_x", filename="a.pdf")
        assert parsed.page_count == 2
        assert parsed.pages[0].page_number == 1
        assert "4.2 billion" in parsed.pages[0].text
        assert parsed.pages[1].has_text
        assert parsed.empty_page_numbers == []

    async def test_empty_page_recorded(self, parser, tmp_path):
        doc = fitz.open()
        doc.new_page()  # empty page: no text
        page2 = doc.new_page()
        page2.insert_text((72, 72), "content here")
        path = str(tmp_path / "b.pdf")
        doc.save(path)
        doc.close()
        data = pathlib.Path(path).read_bytes()
        parsed = await parser.parse(data, document_id="doc_x", filename="b.pdf")
        assert parsed.empty_page_numbers == [1]
        assert parsed.pages[1].has_text

    async def test_rejects_non_pdf(self, parser):
        with pytest.raises(UnsupportedDocumentError):
            await parser.parse(b"GIF89a not a pdf", document_id="doc_x", filename="x.pdf")

    async def test_rejects_corrupt_pdf(self, parser):
        with pytest.raises(PDFParseError):
            await parser.parse(b"%PDF-1.7 garbage not a real pdf body", document_id="doc_x", filename="x.pdf")

    async def test_rejects_encrypted(self, parser, tmp_path):
        data = _build_pdf(str(tmp_path / "enc.pdf"), ["secret"], encrypt=True)
        with pytest.raises(EncryptedPDFError):
            await parser.parse(data, document_id="doc_x", filename="enc.pdf")

    async def test_max_pages_enforced(self, tmp_path):
        parser = PDFParser(max_pages=2)
        data = _build_pdf(str(tmp_path / "c.pdf"), ["one", "two", "three"])
        with pytest.raises(PDFParseError, match="too large") as exc_info:
            await parser.parse(data, document_id="doc_x", filename="c.pdf")
        assert "the limit is 2" in (exc_info.value.safe_detail or "")

    async def test_page_numbering_is_one_based(self, parser, tmp_path):
        data = _build_pdf(str(tmp_path / "d.pdf"), ["p1", "p2", "p3"])
        parsed = await parser.parse(data, document_id="doc_x", filename="d.pdf")
        assert [p.page_number for p in parsed.pages] == [1, 2, 3]

    async def test_benign_metadata_kept(self, parser, tmp_path):
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "text")
        doc.set_metadata({"title": "Annual Report 2025", "author": "ACME", "producer": "Some Producer"})
        path = str(tmp_path / "e.pdf")
        doc.save(path)
        doc.close()
        parsed = await parser.parse(pathlib.Path(path).read_bytes(), document_id="doc_x", filename="e.pdf")
        assert parsed.metadata.get("title") == "Annual Report 2025"
        assert set(parsed.metadata) <= {"title", "author", "subject", "creator", "producer"}
