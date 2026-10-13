"""Query API schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    document_ids: list[str] = Field(default_factory=list, max_length=50)
    top_k: int = Field(default=10, ge=1, le=50)


class SourceCitationModel(BaseModel):
    document_id: str
    filename: str
    page: int
    chunk_id: str
    score: float
    snippet: str


class QueryMetadataModel(BaseModel):
    latency_ms: float
    retrieval_count: int
    reranked_count: int
    model: str
    retrieval_ms: float | None = None
    rerank_ms: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    cache_hit: bool = False
    trace_id: str | None = None

    model_config = {"extra": "allow"}


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceCitationModel]
    metadata: QueryMetadataModel
