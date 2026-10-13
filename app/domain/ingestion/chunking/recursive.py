"""Recursive-character chunker: split on paragraph -> sentence -> word
boundaries, falling back to hard character cuts only when a single unit
exceeds the limit. Preserves page boundaries (chunks never span pages, so
citations always map to an exact page)."""

from __future__ import annotations

import re

from app.domain.ingestion.chunking.base import ChunkData, ChunkingStrategy

_PARAGRAPH_RE = re.compile(r"\n\s*\n")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


class RecursiveCharacterChunker(ChunkingStrategy):
    name = "recursive"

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
        for page_number, text in pages:
            text = text.strip()
            if not text:
                continue
            for piece in self._split_page(text):
                chunks.append(self._make_chunk(document_id, index, page_number, piece, filename))
                index += 1
        return chunks

    def _split_page(self, text: str) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]
        pieces: list[str] = []
        buffer = ""
        for para in _PARAGRAPH_RE.split(text):
            for unit in self._split_paragraph(para):
                if not unit:
                    continue
                if len(buffer) + len(unit) + 1 <= self.chunk_size:
                    buffer = f"{buffer}\n{unit}".strip()
                    continue
                if buffer:
                    pieces.append(buffer)
                    # Carry overlap from the tail of the previous piece.
                    tail = buffer[-self.overlap :] if self.overlap else ""
                    buffer = f"{tail}\n{unit}".strip() if tail else unit
                else:
                    buffer = unit
                # A single unit larger than the limit must be hard-split.
                while len(buffer) > self.chunk_size:
                    pieces.append(buffer[: self.chunk_size])
                    tail = buffer[: self.chunk_size][-self.overlap :] if self.overlap else ""
                    buffer = f"{tail}{buffer[self.chunk_size :]}" if tail else buffer[self.chunk_size :]
        if buffer.strip():
            pieces.append(buffer.strip())
        return [p for p in pieces if p.strip()]

    def _split_paragraph(self, para: str) -> list[str]:
        para = para.strip()
        if len(para) <= self.chunk_size:
            return [para] if para else []
        units: list[str] = []
        for sentence in _SENTENCE_RE.split(para):
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(sentence) > self.chunk_size:
                # Hard-split oversized sentences at word boundaries.
                words = sentence.split(" ")
                current = ""
                for word in words:
                    candidate = f"{current} {word}".strip()
                    if len(candidate) > self.chunk_size and current:
                        units.append(current)
                        current = word[: self.chunk_size]
                    else:
                        current = candidate
                if current:
                    units.append(current)
            else:
                units.append(sentence)
        return units
