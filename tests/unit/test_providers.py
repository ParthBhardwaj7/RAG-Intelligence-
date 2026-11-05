"""Provider selection, cache identity, and collection names."""

from __future__ import annotations

from app.core.config import (
    ChromaSettings,
    EmbeddingSelectionSettings,
    GroqSettings,
    LLMSelectionSettings,
    RetrievalSettings,
    Settings,
)
from app.infrastructure.cache.query_cache import QueryCache
from app.infrastructure.embeddings.factory import build_embedding_provider, build_llm_provider, resolve_llm_choice
from app.infrastructure.embeddings.identity import embedding_fingerprint
from app.infrastructure.vectorstore.chroma_store import ChromaVectorStore


def test_auto_selects_groq_when_only_groq_key_is_set():
    settings = Settings(
        llm=LLMSelectionSettings(provider="auto"),
        groq=GroqSettings(api_key="gsk-test-not-a-real-key"),
        embedding=EmbeddingSelectionSettings(provider="deterministic"),
    )
    assert resolve_llm_choice(settings) == "groq"
    provider = build_llm_provider(settings)
    assert provider.model_name == "openai/gpt-oss-20b"


def test_offline_provider_ignores_unrelated_keys():
    settings = Settings(
        llm=LLMSelectionSettings(provider="offline"),
        embedding=EmbeddingSelectionSettings(provider="deterministic"),
    )
    provider = build_llm_provider(settings)
    assert provider.model_name == "fake-llm"
    embedder = build_embedding_provider(settings)
    assert embedder.model_name == "deterministic-hash-256"
    assert embedder.dimensions == 256


def test_collection_name_includes_embedding_fingerprint():
    store = ChromaVectorStore.from_settings(ChromaSettings())
    model = "fastembed:BAAI/bge-small-en-v1.5:384"
    store.set_embedding_identity(model, 384)
    namespace = "a" * 32
    name = store._namespace_collection_name(namespace)
    assert name.endswith(embedding_fingerprint(model, 384))
    other = ChromaVectorStore.from_settings(ChromaSettings())
    other.set_embedding_identity("deterministic-hash-256", 256)
    assert other._namespace_collection_name(namespace) != name


def test_auto_prefers_groq_when_both_provider_keys_exist():
    from app.core.config import OpenAISettings

    settings = Settings(
        llm=LLMSelectionSettings(provider="auto"),
        groq=GroqSettings(api_key="gsk-test-not-a-real-key"),
        openai=OpenAISettings(api_key="sk-test-1234567890"),
        embedding=EmbeddingSelectionSettings(provider="deterministic"),
    )
    assert resolve_llm_choice(settings) == "groq"
    assert build_llm_provider(settings).model_name == "openai/gpt-oss-20b"


def test_local_embeddings_are_selected_only_when_configured():
    import builtins

    explicit = Settings(
        llm=LLMSelectionSettings(provider="offline"),
        embedding=EmbeddingSelectionSettings(provider="deterministic"),
    )
    assert build_embedding_provider(explicit).model_name == "deterministic-hash-256"

    local = Settings(
        llm=LLMSelectionSettings(provider="offline"),
        embedding=EmbeddingSelectionSettings(provider="local"),
    )
    selected = build_embedding_provider(local)
    assert selected.model_name.startswith("fastembed:")

    real_import = builtins.__import__

    def _blocked(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "app.infrastructure.embeddings.fastembed_provider":
            raise ImportError("fastembed missing")
        return real_import(name, globals, locals, fromlist, level)

    builtins.__import__ = _blocked
    try:
        fallback = build_embedding_provider(local)
    finally:
        builtins.__import__ = real_import
    assert fallback.model_name == "deterministic-hash-256"


def test_unknown_chat_model_costs_zero_and_priced_model_is_positive():
    from app.core.config import OpenAISettings
    from app.infrastructure.llm.openai_provider import OpenAIChatProvider

    priced = OpenAIChatProvider(OpenAISettings(api_key="sk-test-1234567890", chat_model="gpt-4o-mini"))
    assert priced._estimate_cost(1_000_000, 0) > 0
    unknown = OpenAIChatProvider(OpenAISettings(api_key="sk-test-1234567890", chat_model="unknown-model"))
    assert unknown._estimate_cost(1_000, 1_000) == 0.0


def test_query_cache_key_includes_embedding_model():
    cache = QueryCache(None, Settings().cache)
    base = {
        "user_id": "u1",
        "query": "revenue",
        "document_ids": ["doc_a"],
        "document_hashes": ["h1"],
        "retrieval": RetrievalSettings(),
        "model": "llama-3.3-70b-versatile",
    }
    first = cache.build_key(**base, embedding_model="deterministic-hash-256")
    second = cache.build_key(**base, embedding_model="fastembed:BAAI/bge-small-en-v1.5:384")
    assert first != second


import pytest


@pytest.mark.asyncio
async def test_fastembed_provider_execution():
    from app.infrastructure.embeddings.fastembed_provider import FastEmbedProvider

    provider = FastEmbedProvider()
    assert await provider.health_check() is True

    result = await provider.embed_query("testing fastembed provider")
    assert len(result.vectors) == 1
    assert len(result.vectors[0]) == 384
    assert result.usage.input_tokens >= 1
    assert result.usage.latency_ms > 0
    assert result.usage.model == "fastembed:BAAI/bge-small-en-v1.5:384"

