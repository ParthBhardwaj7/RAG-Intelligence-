"""Application configuration.

All configuration is environment-driven (12-factor). Secrets are never hardcoded;
see `.env.example` for the full list of supported variables. Nested groups keep
flat environment variables readable while exposing a typed settings object.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class AppSettings(BaseSettings):
    """Core application settings."""

    model_config = SettingsConfigDict(env_prefix="APP_")

    name: str = "rag-document-intelligence"
    environment: Literal["local", "development", "staging", "production", "test"] = "local"
    debug: bool = False
    # Where the API thinks it is hosted (used for OpenAPI servers / docs only).
    public_url: str = "http://localhost:8000"
    log_level: str = "INFO"
    log_json: bool = True
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000"])
    # Max request body size (bytes). Uploads are additionally capped per-file.
    max_request_body_bytes: int = 60 * 1024 * 1024


class DatabaseSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DB_")

    url: str = "postgresql+asyncpg://rag:rag@localhost:5432/rag"
    echo: bool = False
    pool_size: int = 10
    max_overflow: int = 10
    pool_timeout_seconds: int = 30
    pool_recycle_seconds: int = 1800


class RedisSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="REDIS_")

    url: str = "redis://localhost:6379/0"
    # Timeout for single Redis commands; fails fast instead of hanging requests.
    socket_timeout_seconds: float = 2.0
    socket_connect_timeout_seconds: float = 2.0


class AuthSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AUTH_")

    jwt_secret: str = "change-me-in-production-32b-min"  # noqa: S105 (dev default, length-validated)
    jwt_algorithm: Literal["HS256", "HS512"] = "HS256"
    access_token_expire_minutes: int = 60 * 24
    # bcrypt cost factor; 12 is a good 2024-era balance.
    bcrypt_rounds: int = 12
    min_password_length: int = 10
    # Optional shared secret accepted in the X-Admin-Token header for /admin and
    # eval-mode routes. Unset (the default) means only superusers are admins.
    admin_token: str | None = None

    @field_validator("jwt_secret")
    @classmethod
    def _secret_strength(cls, value: str) -> str:
        if len(value) < 16:
            raise ValueError("AUTH_JWT_SECRET must be at least 16 characters")
        return value


class StorageSettings(BaseSettings):
    """Object storage configuration.

    `backend` selects the implementation:
      * local  - filesystem storage for development/tests
      * s3     - S3-compatible storage (AWS S3, Cloudflare R2, MinIO)
    """

    model_config = SettingsConfigDict(env_prefix="STORAGE_")

    backend: Literal["local", "s3"] = "local"
    local_root: str = "./data/objects"
    s3_endpoint_url: str | None = None
    s3_region: str = "us-east-1"
    s3_bucket: str = "rag-documents"
    s3_access_key_id: str | None = None
    s3_secret_access_key: str | None = None
    s3_force_path_style: bool = True


class GroqSettings(BaseSettings):
    """Groq chat (OpenAI-compatible). Groq does not serve embeddings."""

    model_config = SettingsConfigDict(env_prefix="GROQ_", env_file=".env", extra="ignore")

    api_key: str | None = None
    base_url: str = "https://api.groq.com/openai/v1"
    chat_model: str = "openai/gpt-oss-20b"
    timeout_seconds: float = 60.0
    # USD per 1M tokens (input, output). Estimates, not invoices.
    chat_price_per_mtoken: dict[str, tuple[float, float]] = {
        "openai/gpt-oss-20b": (0.10, 0.50),
        "openai/gpt-oss-120b": (0.15, 0.75),
        "llama-3.3-70b-versatile": (0.59, 0.79),
        "llama-3.1-8b-instant": (0.05, 0.08),
        "qwen/qwen3.8-27b": (0.20, 0.60),
    }


class NvidiaSettings(BaseSettings):
    """NVIDIA NIM chat provider (OpenAI-compatible backup)."""

    model_config = SettingsConfigDict(env_prefix="NVIDIA_", env_file=".env", extra="ignore")

    api_key: str | None = None
    base_url: str = "https://integrate.api.nvidia.com/v1"
    chat_model: str = "nvidia/nemotron-3-ultra-550b-a55b"
    timeout_seconds: float = 60.0
    requests_per_minute: int = 40
    # USD per 1M tokens (input, output). Estimates, not invoices.
    chat_price_per_mtoken: dict[str, tuple[float, float]] = {
        "meta/llama-3.3-70b-instruct": (0.70, 0.90),
        "meta/llama-3.1-70b-instruct": (0.70, 0.90),
        "meta/llama-3.1-8b-instruct": (0.10, 0.20),
    }


class LLMSelectionSettings(BaseSettings):
    """Which chat backend to use. Independent of the embedding backend."""

    model_config = SettingsConfigDict(env_prefix="LLM_", env_file=".env", extra="ignore")

    provider: Literal["auto", "groq", "openai", "nvidia", "offline"] = "auto"


class EmbeddingSelectionSettings(BaseSettings):
    """Which embedding backend to use. Independent of the chat backend."""

    model_config = SettingsConfigDict(env_prefix="EMBEDDING_", env_file=".env", extra="ignore")

    provider: Literal["auto", "local", "openai", "deterministic"] = "auto"
    local_model: str = "BAAI/bge-small-en-v1.5"
    local_dimensions: int = 384


class OpenAISettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="OPENAI_")

    api_key: str | None = None
    base_url: str | None = None
    org_id: str | None = None
    embedding_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-4o-mini"
    embedding_dimensions: int = 1536
    embedding_batch_size: int = 96
    llm_timeout_seconds: float = 60.0
    llm_temperature: float = 0.1
    llm_max_output_tokens: int = 1024
    max_retries: int = 4
    # USD per 1M tokens, keyed by model name (input, output). Update when pricing changes.
    chat_price_per_mtoken: dict[str, tuple[float, float]] = {
        "gpt-4o-mini": (0.15, 0.60),
        "gpt-4o": (2.50, 10.00),
        "gpt-4.1-mini": (0.40, 1.60),
    }
    embedding_price_per_mtoken: dict[str, float] = {
        "text-embedding-3-small": 0.02,
        "text-embedding-3-large": 0.13,
    }


class ChromaSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CHROMA_")

    # http  -> Chroma server (recommended; used in docker compose / production)
    # local -> embedded persistent client (single-process dev fallback)
    mode: Literal["http", "local"] = "http"
    host: str = "localhost"
    port: int = 8001
    persist_dir: str = "./data/chroma"
    collection_prefix: str = "rag_docs"
    # Distance threshold mapped from cosine distance; lower distance = more similar.
    max_distance: float = 0.55
    # Short hash of embedding model + dimension. Set at boot so a 384-d index
    # never shares a collection with a 1536-d index. Empty keeps the legacy name.
    embedding_fingerprint: str = ""


class RetrievalSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RETRIEVAL_")

    strategy: Literal["dense", "keyword", "hybrid"] = "hybrid"
    default_top_k: int = 10
    max_top_k: int = 50
    candidate_multiplier: int = 3  # fetch top_k * multiplier candidates pre-rerank
    rerank_candidate_count: int = 20
    final_context_count: int = 5
    enable_reranker: bool = True
    # Hybrid retrieval fusion weights.
    dense_weight: float = 0.7
    keyword_weight: float = 0.3
    rrf_k: int = 60
    min_similarity: float = 0.0  # cosine similarity floor for candidate chunks


class IngestionSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="INGEST_")

    max_file_size_bytes: int = 50 * 1024 * 1024  # 50 MB
    max_pages: int = 1500
    chunk_size: int = 1000
    chunk_overlap: int = 150
    chunking_strategy: Literal["fixed", "recursive"] = "recursive"
    job_max_attempts: int = 3
    retry_backoff_base_seconds: int = 30
    # Redis Streams settings.
    stream_key: str = "ingestion:jobs"
    consumer_group: str = "ingestion-workers"
    consumer_name: str = "worker-1"
    # Idle time before a pending message is claimed from a dead consumer.
    claim_idle_ms: int = 120_000
    # Re-embed reuse: identical chunk content across documents reuses cached vectors.
    embedding_cache_ttl_seconds: int = 60 * 60 * 24 * 7


class RateLimitSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RATELIMIT_")

    enabled: bool = True
    requests_per_minute: int = 120
    query_requests_per_minute: int = 30
    upload_requests_per_minute: int = 20
    burst_multiplier: int = 2


class CacheSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CACHE_")

    query_cache_enabled: bool = True
    query_cache_ttl_seconds: int = 900
    cache_version: str = "v1"  # bump to invalidate all cached answers


class LangfuseSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LANGFUSE_", env_file=".env", extra="ignore")

    public_key: str | None = None
    secret_key: str | None = None
    host: str = "https://cloud.langfuse.com"
    enabled: bool = True
    sample_rate: float = 1.0
    # Truncate chunk text before sending to Langfuse to avoid storing full documents.
    max_chunk_chars_logged: int = 400


class Settings(BaseSettings):
    """Root settings object aggregating all groups."""

    app: AppSettings = Field(default_factory=AppSettings)
    db: DatabaseSettings = Field(default_factory=DatabaseSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    auth: AuthSettings = Field(default_factory=AuthSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    openai: OpenAISettings = Field(default_factory=OpenAISettings)
    groq: GroqSettings = Field(default_factory=GroqSettings)
    nvidia: NvidiaSettings = Field(default_factory=NvidiaSettings)
    llm: LLMSelectionSettings = Field(default_factory=LLMSelectionSettings)
    embedding: EmbeddingSelectionSettings = Field(default_factory=EmbeddingSelectionSettings)
    chroma: ChromaSettings = Field(default_factory=ChromaSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    ingest: IngestionSettings = Field(default_factory=IngestionSettings)
    rate_limit: RateLimitSettings = Field(default_factory=RateLimitSettings)
    cache: CacheSettings = Field(default_factory=CacheSettings)
    langfuse: LangfuseSettings = Field(default_factory=LangfuseSettings)

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached process-wide settings instance."""
    return Settings()


def reset_settings_cache() -> None:
    """Clear the cached settings (used by tests to reload from env)."""
    get_settings.cache_clear()
