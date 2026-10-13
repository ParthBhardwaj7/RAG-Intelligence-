"""Citation extraction + validation.

The LLM is instructed to cite blocks as [n]. This module:
  * extracts citation markers from the answer,
  * maps them to the exact chunks used as context,
  * drops out-of-range markers (a model hallucinating block [7] when only 5
    blocks exist) and flags the answer as partially uncited,
  * returns the deduplicated source list in first-mention order.

Citations are only ever produced from chunks that were actually placed in the
prompt — invented sources are structurally impossible beyond marker forgery,
which is filtered here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.domain.retrieval.base import RetrievedChunk

_CITATION_RE = re.compile(r"\[(\d{1,2})\]")
_RANGE_RE = re.compile(r"\[(\d{1,2})\s*[-–]\s*(\d{1,2})\]")  # noqa: RUF001 (en dash accepted)


@dataclass(slots=True)
class SourceCitation:
    document_id: str
    filename: str
    page: int
    chunk_id: str
    score: float
    snippet: str

    def to_dict(self) -> dict:
        return {
            "document_id": self.document_id,
            "filename": self.filename,
            "page": self.page,
            "chunk_id": self.chunk_id,
            "score": round(self.score, 4),
            "snippet": self.snippet,
        }


@dataclass(slots=True)
class CitationResult:
    sources: list[SourceCitation]
    cited_block_numbers: list[int]
    invalid_block_numbers: list[int]
    # True when the model produced no markers at all (still returns the
    # context chunks as sources, but the UI can badge the answer).
    no_citations_found: bool


def _to_citation(chunk: RetrievedChunk) -> SourceCitation:
    return SourceCitation(
        document_id=chunk.document_id,
        filename=str(chunk.metadata.get("filename", "document")),
        page=chunk.page_number,
        chunk_id=chunk.chunk_id,
        score=chunk.score,
        snippet=chunk.content[:240],
    )


def extract_citations(answer: str, context_chunks: list[RetrievedChunk]) -> CitationResult:
    if not context_chunks:
        return CitationResult([], [], [], True)

    numbers: list[int] = []
    for match in _CITATION_RE.finditer(answer):
        numbers.append(int(match.group(1)))

    valid: list[int] = []
    invalid: list[int] = []
    seen: set[int] = set()
    for n in numbers:
        if 1 <= n <= len(context_chunks):
            if n not in seen:
                seen.add(n)
                valid.append(n)
        else:
            invalid.append(n)

    sources: list[SourceCitation] = []
    if valid:
        sources = [_to_citation(context_chunks[n - 1]) for n in valid]
    else:
        # Model ignored the citation instruction; fall back to the context that
        # actually fed the answer so the user can always inspect provenance.
        sources = [_to_citation(c) for c in context_chunks]
    return CitationResult(
        sources=sources,
        cited_block_numbers=valid,
        invalid_block_numbers=sorted(set(invalid)),
        no_citations_found=not valid,
    )


def strip_unresolved_markers(answer: str, context_count: int) -> str:
    """Remove markers like [12] when only `context_count` blocks exist, so the
    user never sees a citation pointing nowhere."""

    def _sub(match: re.Match[str]) -> str:
        n = int(match.group(1))
        return match.group(0) if 1 <= n <= context_count else ""

    cleaned = _RANGE_RE.sub("", _CITATION_RE.sub(_sub, answer))
    return re.sub(r"  +", " ", cleaned).strip()
