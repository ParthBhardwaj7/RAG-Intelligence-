"""Chunker factory — selects the configured strategy."""

from __future__ import annotations

from app.core.config import IngestionSettings
from app.domain.ingestion.chunking.base import ChunkingStrategy
from app.domain.ingestion.chunking.fixed_size import FixedSizeChunker
from app.domain.ingestion.chunking.layout_chunker import LayoutAwareChunker
from app.domain.ingestion.chunking.recursive import RecursiveCharacterChunker


def build_chunker(settings: IngestionSettings) -> ChunkingStrategy:
    if settings.chunking_strategy == "fixed":
        return FixedSizeChunker(chunk_size=settings.chunk_size, overlap=settings.chunk_overlap)
    if settings.chunking_strategy == "layout":
        return LayoutAwareChunker(chunk_size=settings.chunk_size, overlap=settings.chunk_overlap)
    return RecursiveCharacterChunker(chunk_size=settings.chunk_size, overlap=settings.chunk_overlap)
