"""Query API schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    document_ids: list[str] = Field(default_factory=list, max_length=50)
    top_k: int = Field(default=10, ge=1, le=50)
    strategy: Literal["dense", "keyword", "hybrid", "multi_query"] | None = None
    rerank: bool | None = None
    section: str | None = Field(default=None, description="Metadata section filter")
    category: str | None = Field(default=None, description="Metadata category filter")
    rewrite: bool | None = Field(default=False, description="Enable query rewriting")
    compress: bool | None = Field(default=False, description="Enable context compression")
    include_debug: bool = Field(default=False, description="Include debug retrieval and stage timing info")
    llm_model: str | None = Field(default=None, description="Per-request LLM model override")
    prompt_version: str | None = Field(default=None, description="Per-request prompt version override")
    embedding_model: str | None = Field(default=None, description="Per-request embedding model override")
    chunk_strategy: str | None = Field(default=None, description="Per-request chunking strategy override")
    collection_override: str | None = Field(
        default=None,
        pattern=r"^rag_eval_[a-z0-9_]{1,64}$",
        description="Per-request collection override behind eval hooks (strictly rag_eval_* only)",
    )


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
    debug: dict | None = None
