"""Prometheus metrics for HTTP, ingestion, retrieval, and cost tracking."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency in seconds",
    labelnames=["method", "route", "status"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
)
REQUESTS_TOTAL = Counter(
    "http_requests_total",
    "Total HTTP requests",
    labelnames=["method", "route", "status"],
)
REQUESTS_IN_PROGRESS = Gauge(
    "http_requests_in_progress",
    "Requests currently being served",
)
ERRORS_TOTAL = Counter(
    "http_errors_total",
    "Total 4xx/5xx responses",
    labelnames=["method", "route", "status"],
)

DOCUMENTS_UPLOADED = Counter(
    "documents_uploaded_total",
    "Documents uploaded",
)
INGESTION_JOBS = Counter(
    "ingestion_jobs_total",
    "Ingestion jobs by terminal status",
    labelnames=["status"],
)
INGESTION_STAGE_SECONDS = Histogram(
    "ingestion_stage_seconds",
    "Duration of each ingestion stage",
    labelnames=["stage"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300),
)
QUEUE_DEPTH = Gauge(
    "ingestion_queue_depth",
    "Approximate number of pending messages in the ingestion stream",
)
CHUNKS_INDEXED = Counter(
    "chunks_indexed_total",
    "Chunks written to the vector store",
)

RETRIEVAL_LATENCY = Histogram(
    "retrieval_latency_seconds",
    "Retrieval (vector+keyword) latency",
    labelnames=["strategy"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
RERANK_LATENCY = Histogram(
    "rerank_latency_seconds",
    "Reranking latency",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
EMBEDDING_LATENCY = Histogram(
    "embedding_latency_seconds",
    "Embedding provider latency",
    labelnames=["kind"],  # query | document
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
)
LLM_LATENCY = Histogram(
    "llm_latency_seconds",
    "LLM generation latency",
    labelnames=["model"],
    buckets=(0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
)

TOKENS_USED = Counter(
    "tokens_used_total",
    "LLM/embedding tokens consumed",
    labelnames=["model", "kind"],  # kind: input | output
)
ESTIMATED_COST_USD = Counter(
    "estimated_cost_usd_total",
    "Estimated USD cost of LLM/embedding usage",
    labelnames=["model", "operation"],
)
CACHE_HITS = Counter(
    "query_cache_hits_total",
    "Query answers served from cache",
)
CACHE_MISSES = Counter(
    "query_cache_misses_total",
    "Query answers requiring full pipeline execution",
)
RATE_LIMIT_REJECTED = Counter(
    "rate_limit_rejected_total",
    "Requests rejected by the rate limiter",
)


def record_request(method: str, route: str, status: int, duration_ms: float) -> None:
    REQUEST_LATENCY.labels(method=method, route=route, status=str(status)).observe(duration_ms / 1000)
    REQUESTS_TOTAL.labels(method=method, route=route, status=str(status)).inc()
    if status >= 400:
        ERRORS_TOTAL.labels(method=method, route=route, status=str(status)).inc()


def record_tokens(model: str, input_tokens: int, output_tokens: int) -> None:
    if input_tokens:
        TOKENS_USED.labels(model=model, kind="input").inc(input_tokens)
    if output_tokens:
        TOKENS_USED.labels(model=model, kind="output").inc(output_tokens)


def record_cost(model: str, operation: str, cost_usd: float) -> None:
    if cost_usd > 0:
        ESTIMATED_COST_USD.labels(model=model, operation=operation).inc(cost_usd)


def observe_stage(stage: str, seconds: float) -> None:
    INGESTION_STAGE_SECONDS.labels(stage=stage).observe(seconds)
