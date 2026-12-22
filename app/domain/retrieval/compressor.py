"""Context compression for retrieved chunks.

Filters and compresses retrieved chunks at sentence-level to prune irrelevant
text, minimize prompt bloat, reduce token cost, and focus LLM attention
strictly on answering evidence without breaking citation mappings.
"""

from __future__ import annotations

import re

import structlog

from app.domain.retrieval.base import RetrievedChunk

logger = structlog.stdlib.get_logger("retrieval.compressor")

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"\w+")

_STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "if",
    "because",
    "as",
    "what",
    "which",
    "this",
    "that",
    "these",
    "those",
    "then",
    "just",
    "so",
    "than",
    "such",
    "both",
    "through",
    "about",
    "for",
    "is",
    "of",
    "while",
    "during",
    "to",
    "from",
    "in",
    "out",
    "on",
    "off",
    "over",
    "under",
    "again",
    "further",
    "once",
    "here",
    "there",
    "when",
    "where",
    "why",
    "how",
    "all",
    "any",
    "each",
    "few",
    "more",
    "most",
    "other",
    "some",
    "no",
    "nor",
    "not",
    "only",
    "own",
    "same",
    "too",
    "very",
    "can",
    "will",
    "don",
    "should",
    "now",
    "be",
    "was",
    "were",
    "are",
}


class ContextCompressor:
    """Extracts salient sentences from retrieved chunks to minimize prompt length."""

    def __init__(self, min_sentence_overlap: float = 0.15, max_sentences_per_chunk: int = 3) -> None:
        self.min_sentence_overlap = min_sentence_overlap
        self.max_sentences_per_chunk = max_sentences_per_chunk

    def compress_chunk(self, query: str, chunk: RetrievedChunk) -> RetrievedChunk:
        """Prune non-relevant sentences from a chunk, preserving citations and metadata."""
        query_words = {w for w in _WORD_RE.findall(query.lower()) if w not in _STOPWORDS}
        if not query_words:
            # Fall back to all words if query only contains stop words
            query_words = set(_WORD_RE.findall(query.lower()))
            if not query_words:
                return chunk

        sentences = _SENTENCE_SPLIT_RE.split(chunk.content.strip())
        if len(sentences) <= 2:
            return chunk

        scored_sentences: list[tuple[float, int, str]] = []  # (score, original_index, sentence)
        for idx, s in enumerate(sentences):
            s_clean = s.strip()
            if not s_clean:
                continue
            words = {w for w in _WORD_RE.findall(s_clean.lower()) if w not in _STOPWORDS}
            if not words:
                continue
            overlap = len(query_words & words) / max(1, len(query_words))
            # Keep numbers and currency
            has_numbers = any(char.isdigit() or char in ("$", "%", "€", "£") for char in s_clean)
            bonus = 0.2 if has_numbers and overlap > 0 else 0.0
            score = overlap + bonus
            scored_sentences.append((score, idx, s_clean))

        # Select top salient sentences above threshold
        relevant = [item for item in scored_sentences if item[0] >= self.min_sentence_overlap]
        if not relevant:
            # If none exceed threshold, keep the single highest scoring sentence
            scored_sentences.sort(key=lambda x: x[0], reverse=True)
            relevant = scored_sentences[:1]

        relevant.sort(key=lambda x: x[0], reverse=True)
        top_k = relevant[: self.max_sentences_per_chunk]

        # Re-sort by original document order
        top_k.sort(key=lambda x: x[1])
        compressed_text = " ".join(item[2] for item in top_k)

        return RetrievedChunk(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            page_number=chunk.page_number,
            chunk_index=chunk.chunk_index,
            content=compressed_text,
            score=chunk.score,
            metadata={
                **chunk.metadata,
                "compressed": True,
                "orig_chars": len(chunk.content),
                "compressed_chars": len(compressed_text),
            },
        )

    def compress_all(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Compress a list of retrieved chunks."""
        return [self.compress_chunk(query, c) for c in chunks]
