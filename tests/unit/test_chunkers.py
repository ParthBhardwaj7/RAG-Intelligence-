"""Unit tests: fixed-size and recursive chunkers."""

from __future__ import annotations

import pytest

from app.domain.ingestion.chunking.factory import build_chunker
from app.domain.ingestion.chunking.fixed_size import FixedSizeChunker
from app.domain.ingestion.chunking.recursive import RecursiveCharacterChunker

PAGES = [
    (1, "Alpha paragraph about revenue. " * 40),
    (2, "Beta paragraph about costs. " * 10),
]


class TestFixedSizeChunker:
    def test_produces_contiguous_indices(self):
        chunker = FixedSizeChunker(chunk_size=200, overlap=40)
        chunks = chunker.chunk("doc_x", PAGES, filename="f.pdf")
        assert [c.chunk_index for c in chunks] == list(range(len(chunks)))

    def test_respects_chunk_size_and_overlap(self):
        chunker = FixedSizeChunker(chunk_size=200, overlap=40)
        chunks = chunker.chunk("doc_x", PAGES, filename="f.pdf")
        assert chunks, "expected chunks"
        for c in chunks:
            assert len(c.content) <= 200

    def test_overlap_window_exact_on_controlled_text(self):
        chunker = FixedSizeChunker(chunk_size=200, overlap=40)
        text = "0123456789" * 60  # 600 whitespace-free chars
        chunks = chunker.chunk("doc_x", [(1, text)], filename="f.pdf")
        assert len(chunks) >= 3
        # step = chunk_size - overlap = 160: chunk1 starts at 160, chunk0 ends at 200.
        assert chunks[1].content[:40] == chunks[0].content[-40:]
        assert chunks[1].content[:40] == text[160:200]

    def test_empty_pages_skipped(self):
        chunker = FixedSizeChunker(chunk_size=200, overlap=40)
        chunks = chunker.chunk("doc_x", [(1, ""), (2, "real text")], filename="f.pdf")
        assert all(c.page_number == 2 for c in chunks)

    def test_invalid_config_rejected(self):
        with pytest.raises(ValueError):
            FixedSizeChunker(chunk_size=10)
        with pytest.raises(ValueError):
            FixedSizeChunker(chunk_size=100, overlap=100)

    def test_deterministic_ids(self):
        chunker = FixedSizeChunker(chunk_size=200, overlap=40)
        first = chunker.chunk("doc_x", PAGES, filename="f.pdf")
        second = chunker.chunk("doc_x", PAGES, filename="f.pdf")
        assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
        assert all(c.chunk_id.startswith("chk_") for c in first)


class TestRecursiveChunker:
    def test_splits_long_pages(self):
        chunker = RecursiveCharacterChunker(chunk_size=300, overlap=50)
        text = ("Sentence one is here. " * 3 + "\n\n") * 20
        chunks = chunker.chunk("doc_x", [(1, text)], filename="f.pdf")
        assert len(chunks) > 1
        assert all(len(c.content) <= 300 + 100 for c in chunks), "recursive chunks should stay near the size limit"

    def test_short_page_single_chunk(self):
        chunker = RecursiveCharacterChunker(chunk_size=1000, overlap=100)
        chunks = chunker.chunk("doc_x", [(1, "short text")], filename="f.pdf")
        assert len(chunks) == 1
        assert chunks[0].content == "short text"

    def test_never_spans_pages(self):
        chunker = RecursiveCharacterChunker(chunk_size=100, overlap=20)
        pages = [(1, "word " * 200), (2, "other " * 200)]
        chunks = chunker.chunk("doc_x", pages, filename="f.pdf")
        page_numbers = {c.page_number for c in chunks}
        assert page_numbers == {1, 2}

    def test_hard_split_of_giant_sentence(self):
        chunker = RecursiveCharacterChunker(chunk_size=120, overlap=10)
        text = "A" * 500
        chunks = chunker.chunk("doc_x", [(1, text)], filename="f.pdf")
        assert len(chunks) >= 4
        assert all(len(c.content) <= 130 for c in chunks)

    def test_metadata_records_strategy(self):
        chunker = RecursiveCharacterChunker(chunk_size=500, overlap=50)
        chunks = chunker.chunk("doc_x", [(1, "hello world")], filename="f.pdf")
        assert chunks[0].metadata["chunking_strategy"] == "recursive"
        assert chunks[0].metadata["filename"] == "f.pdf"


class TestFactory:
    def test_builds_configured_strategy(self):
        class S:
            chunking_strategy = "fixed"
            chunk_size = 256
            chunk_overlap = 32

        chunker = build_chunker(S())
        assert isinstance(chunker, FixedSizeChunker)
        assert chunker.chunk_size == 256

        S.chunking_strategy = "recursive"
        assert isinstance(build_chunker(S()), RecursiveCharacterChunker)
