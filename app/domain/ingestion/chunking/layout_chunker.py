"""Layout-aware and section-aware chunker.

Detects document sections, headings, and table blocks, attaching section
hierarchy and contextual metadata to each chunk. Chunks respect section
boundaries so conceptual topics remain intact.
"""

from __future__ import annotations

import re

from app.domain.ingestion.chunking.base import ChunkData, ChunkingStrategy, deterministic_chunk_id, hash_content

_HEADING_PATTERNS = [
    re.compile(r"^(#{1,6})\s+(.+)$"),  # Markdown heading: # Heading
    re.compile(r"^(\d+(\.\d+)*)\s+([A-Z][A-Za-z0-9\s]{2,60})$"),  # 1.1 Section Title
    re.compile(r"^[A-Z][A-Z0-9\s,\-\:]{3,60}$"),  # ALL CAPS HEADING
]

_TABLE_INDICATOR = re.compile(r"^\|(.+\|)+$")


class LayoutAwareChunker(ChunkingStrategy):
    name = "layout"

    def __init__(self, chunk_size: int = 1000, overlap: int = 150) -> None:
        if chunk_size < 100:
            raise ValueError("chunk_size must be >= 100")
        if not 0 <= overlap < chunk_size:
            raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(
        self,
        document_id: str,
        pages: list[tuple[int, str]],
        *,
        filename: str = "document.pdf",
        category: str | None = None,
        date: str | None = None,
    ) -> list[ChunkData]:
        chunks: list[ChunkData] = []
        index = 0
        current_section = "General"

        for page_number, text in pages:
            text = text.strip()
            if not text:
                continue

            # Parse paragraphs and section headers on this page
            paragraphs = re.split(r"\n\s*\n", text)
            page_units: list[tuple[str, str, str]] = []  # (section, unit_text, unit_type)

            for para in paragraphs:
                para_clean = para.strip()
                if not para_clean:
                    continue

                # Check if paragraph is or starts with a section heading
                lines = para_clean.splitlines()
                first_line = lines[0].strip()

                is_heading = False
                for pattern in _HEADING_PATTERNS:
                    m = pattern.match(first_line)
                    if m and len(lines) <= 2:  # Short paragraph that acts as header
                        current_section = m.group(0).lstrip("#").strip()
                        is_heading = True
                        break

                if is_heading:
                    continue

                # Detect table block
                is_table = any(_TABLE_INDICATOR.match(ln.strip()) for ln in lines if ln.strip())
                unit_type = "table" if is_table else "prose"

                page_units.append((current_section, para_clean, unit_type))

            # Group units within the same section and page into chunks
            sec_buffer = ""
            active_sec = current_section
            active_type = "prose"

            for sec, unit_text, u_type in page_units:
                if sec != active_sec and sec_buffer:
                    # Section boundary crossed: flush current buffer
                    for piece in self._split_text(sec_buffer):
                        chunks.append(
                            self._create_chunk(
                                document_id=document_id,
                                chunk_index=index,
                                page_number=page_number,
                                content=piece,
                                filename=filename,
                                section=active_sec,
                                chunk_type=active_type,
                                category=category,
                                date=date,
                            )
                        )
                        index += 1
                    sec_buffer = unit_text
                    active_sec = sec
                    active_type = u_type
                    continue

                active_sec = sec
                if u_type == "table":
                    active_type = "table"

                if len(sec_buffer) + len(unit_text) + 2 <= self.chunk_size:
                    sec_buffer = f"{sec_buffer}\n\n{unit_text}".strip() if sec_buffer else unit_text
                else:
                    if sec_buffer:
                        for piece in self._split_text(sec_buffer):
                            chunks.append(
                                self._create_chunk(
                                    document_id=document_id,
                                    chunk_index=index,
                                    page_number=page_number,
                                    content=piece,
                                    filename=filename,
                                    section=active_sec,
                                    chunk_type=active_type,
                                    category=category,
                                    date=date,
                                )
                            )
                            index += 1
                        sec_buffer = unit_text
                    else:
                        sec_buffer = unit_text

            if sec_buffer:
                for piece in self._split_text(sec_buffer):
                    chunks.append(
                        self._create_chunk(
                            document_id=document_id,
                            chunk_index=index,
                            page_number=page_number,
                            content=piece,
                            filename=filename,
                            section=active_sec,
                            chunk_type=active_type,
                            category=category,
                            date=date,
                        )
                    )
                    index += 1

        return chunks

    def _split_text(self, text: str) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]

        pieces: list[str] = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            if end >= len(text):
                pieces.append(text[start:].strip())
                break

            # Try to break at a paragraph or sentence boundary
            cut = text.rfind("\n", start, end)
            if cut == -1 or cut <= start:
                cut = text.rfind(". ", start, end)
            if cut == -1 or cut <= start:
                cut = end
            else:
                cut += 1

            piece = text[start:cut].strip()
            if piece:
                pieces.append(piece)
            start = max(start + 1, cut - self.overlap)

        return pieces

    def _create_chunk(
        self,
        document_id: str,
        chunk_index: int,
        page_number: int,
        content: str,
        filename: str,
        section: str,
        chunk_type: str,
        category: str | None,
        date: str | None,
    ) -> ChunkData:
        content = content.strip()
        metadata = {
            "filename": filename,
            "chunking_strategy": self.name,
            "section": section,
            "chunk_type": chunk_type,
            "page_number": page_number,
            "document_id": document_id,
        }
        if category:
            metadata["category"] = category
        if date:
            metadata["date"] = date

        return ChunkData(
            document_id=document_id,
            chunk_index=chunk_index,
            page_number=page_number,
            content=content,
            content_hash=hash_content(content),
            chunk_id=deterministic_chunk_id(document_id, chunk_index),
            metadata=metadata,
        )
