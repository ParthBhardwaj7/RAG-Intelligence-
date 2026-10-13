"""Fixed-size chunker: hard character windows with configurable overlap."""

from __future__ import annotations

from app.domain.ingestion.chunking.base import ChunkData, ChunkingStrategy


class FixedSizeChunker(ChunkingStrategy):
    name = "fixed"

    def __init__(self, chunk_size: int = 1000, overlap: int = 150) -> None:
        if chunk_size < 50:
            raise ValueError("chunk_size must be >= 50")
        if not 0 <= overlap < chunk_size:
            raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(
        self, document_id: str, pages: list[tuple[int, str]], *, filename: str = "document.pdf"
    ) -> list[ChunkData]:
        chunks: list[ChunkData] = []
        index = 0
        step = self.chunk_size - self.overlap
        for page_number, text in pages:
            text = text.strip()
            if not text:
                continue
            if len(text) <= self.chunk_size:
                chunks.append(self._make_chunk(document_id, index, page_number, text, filename))
                index += 1
                continue
            start = 0
            while start < len(text):
                window = text[start : start + self.chunk_size]
                # Avoid emitting a tiny trailing sliver that is fully covered
                # by the previous chunk's overlap.
                if start > 0 and len(window) <= self.overlap:
                    break
                chunks.append(self._make_chunk(document_id, index, page_number, window, filename))
                index += 1
                if start + self.chunk_size >= len(text):
                    break
                start += step
        return chunks
