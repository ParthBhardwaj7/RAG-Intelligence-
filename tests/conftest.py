"""Shared test configuration.

Environment is pointed at the docker-compose.test.yml services. Integration,
e2e, and security tests skip with a clear message when those services are not
reachable (e.g. plain `pytest -m unit` on a laptop without Docker).
"""

from __future__ import annotations

import os
import pathlib
import uuid

# ---- Environment before any app import --------------------------------------
_TEST_ROOT = pathlib.Path(__file__).parent
os.environ.setdefault("DB_URL", "postgresql+asyncpg://rag:rag@localhost:5433/rag_test")
os.environ.setdefault("REDIS_URL", "redis://localhost:6380/0")
os.environ.setdefault("CHROMA_MODE", "http")
os.environ.setdefault("CHROMA_HOST", "localhost")
os.environ.setdefault("CHROMA_PORT", "8002")
os.environ.setdefault("STORAGE_BACKEND", "local")
os.environ.setdefault("STORAGE_LOCAL_ROOT", str(_TEST_ROOT / ".tmp-storage"))
os.environ.setdefault("AUTH_JWT_SECRET", "test-secret-key-0123456789abcdef")
os.environ.setdefault("APP_ENVIRONMENT", "test")
os.environ.setdefault("APP_LOG_LEVEL", "WARNING")
os.environ.setdefault("AUTH_ADMIN_TOKEN", "test-admin-token-0123456789abcdef")
os.environ.setdefault("INGEST_JOB_MAX_ATTEMPTS", "2")
os.environ.setdefault("INGEST_RETRY_BACKOFF_BASE_SECONDS", "1")
# Isolate test traffic from any locally running worker sharing the Redis DB:
# tests use their own stream/consumer group so a stray `run_worker` process
# cannot steal test jobs (this actually happened during development).
os.environ.setdefault("INGEST_STREAM_KEY", "test:ingestion:jobs")
os.environ.setdefault("INGEST_CONSUMER_GROUP", "test-ingestion-workers")
# Tests stay on offline providers even when a developer .env has live keys.
os.environ["LLM_PROVIDER"] = "offline"
os.environ["EMBEDDING_PROVIDER"] = "deterministic"
os.environ["GROQ_CHAT_MODEL"] = "openai/gpt-oss-20b"

import pytest  # noqa: E402
import pytest_asyncio  # noqa: E402

SERVICE_HOSTS = {
    "postgres": ("localhost", 5433),
    "redis": ("localhost", 6380),
    "chroma": ("localhost", 8002),
}


def _service_available(name: str) -> bool:
    import socket

    host, port = SERVICE_HOSTS[name]
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


requires_services = pytest.mark.skipif(
    not all(_service_available(name) for name in SERVICE_HOSTS),
    reason="integration services not running: docker compose -f docker-compose.test.yml up -d --wait",
)


def pytest_collection_modifyitems(config, items):
    """Auto-tag tests by directory so markers don't need repeating."""
    for item in items:
        path = str(item.fspath)
        if f"{os.sep}unit{os.sep}" in path:
            item.add_marker(pytest.mark.unit)
        elif f"{os.sep}integration{os.sep}" in path:
            item.add_marker(pytest.mark.integration)
            item.add_marker(requires_services)
        elif f"{os.sep}e2e{os.sep}" in path:
            item.add_marker(pytest.mark.e2e)
            item.add_marker(requires_services)
        elif f"{os.sep}security{os.sep}" in path:
            item.add_marker(pytest.mark.security)
            item.add_marker(requires_services)
        elif f"{os.sep}smoke{os.sep}" in path:
            item.add_marker(pytest.mark.smoke)
            item.add_marker(requires_services)
        elif f"{os.sep}resilience{os.sep}" in path:
            item.add_marker(pytest.mark.resilience)
            item.add_marker(requires_services)


@pytest.fixture()
def settings():
    from app.core.config import reset_settings_cache

    reset_settings_cache()
    from app.core.config import get_settings

    yield get_settings()
    reset_settings_cache()


@pytest_asyncio.fixture()
async def db_engine(settings):
    from sqlalchemy.ext.asyncio import create_async_engine

    from app.infrastructure.database import models  # noqa: F401
    from app.infrastructure.database.session import init_models

    engine = create_async_engine(settings.db.url, pool_pre_ping=True)
    await init_models(engine)
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture()
async def session_factory(db_engine):
    from app.infrastructure.database.session import create_session_factory

    return create_session_factory(db_engine)


@pytest_asyncio.fixture()
async def clean_db(db_engine):
    """Truncate all tables between tests (keeps schema)."""
    from sqlalchemy import text

    async with db_engine.begin() as conn:
        await conn.execute(text("TRUNCATE users, documents, ingestion_jobs, chunks, queries, blob_backup CASCADE"))
    yield


@pytest_asyncio.fixture()
async def redis_client(settings):
    import redis.asyncio as aioredis

    client = aioredis.from_url(settings.redis.url, decode_responses=True)
    yield client
    try:
        await client.flushdb()
        await client.aclose()
    except Exception:
        pass


@pytest.fixture()
def storage(settings, tmp_path):
    from app.infrastructure.storage.local_storage import LocalFileStorage

    return LocalFileStorage(tmp_path / "objects")


@pytest.fixture()
def fake_llm():
    from app.infrastructure.llm.fake_provider import FakeLLMProvider

    return FakeLLMProvider()


@pytest.fixture()
def fake_embeddings():
    from app.infrastructure.embeddings.deterministic_provider import (
        DeterministicEmbeddingProvider,
    )

    return DeterministicEmbeddingProvider(dimensions=256)


@pytest.fixture()
def chroma_store(settings):
    from app.infrastructure.vectorstore.chroma_store import ChromaVectorStore

    return ChromaVectorStore.from_settings(settings.chroma)


@pytest.fixture()
def vector_store(chroma_store):
    return chroma_store


@pytest.fixture()
def query_cache(redis_client, settings):
    from app.infrastructure.cache.query_cache import QueryCache

    return QueryCache(redis_client, settings.cache)


# ---- PDF fixtures ------------------------------------------------------------
import fitz  # noqa: E402


def make_pdf(pages: list[str], path: pathlib.Path, *, title: str = "Test Document") -> pathlib.Path:
    """Create a real multi-page PDF with known text content."""
    doc = fitz.open()
    for i, text in enumerate(pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"Page {i + 1}", fontsize=10)
        page.insert_textbox(fitz.Rect(72, 100, 540, 780), text, fontsize=11)
    doc.set_metadata({"title": title})
    doc.save(path)
    doc.close()
    return path


@pytest.fixture()
def sample_pdf_bytes(tmp_path):
    path = make_pdf(
        [
            "The Eiffel Tower is a wrought-iron lattice tower in Paris, France. "
            "It was completed in 1889 and stands 330 metres tall.",
            "Photosynthesis converts sunlight, water and carbon dioxide into "
            "glucose and oxygen inside plant chloroplasts.",
        ],
        tmp_path / "sample.pdf",
    )
    return path.read_bytes()


@pytest.fixture()
def api_user_factory(clean_db, redis_client):
    """Register + login helper returning (user_id, headers)."""
    from fastapi.testclient import TestClient

    from app.main import app

    def _make(email: str | None = None, password: str = "Sup3rSecretPass!"):
        with TestClient(app, raise_server_exceptions=False) as client:
            email = email or f"user-{uuid.uuid4().hex[:10]}@example.com"
            r = client.post("/api/v1/auth/register", json={"email": email, "password": password})
            assert r.status_code == 201, r.text
            r = client.post("/api/v1/auth/login", json={"email": email, "password": password})
            assert r.status_code == 200, r.text
            token = r.json()["access_token"]
        return email, password, token

    return _make


def auth_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest_asyncio.fixture()
async def api_app(clean_db, redis_client, settings):
    """Full ASGI app with a manually-built container on the test event loop.

    httpx.ASGITransport does not run FastAPI lifespan, so the fixture wires
    app.state.container itself — giving tests one loop for HTTP + worker.
    """
    import httpx

    from app.api.deps import build_container
    from app.main import app

    container = build_container(settings)
    # Give tests a handle for scripting the fake LLM.
    fake_llm = container.llm
    app.state.container = container
    transport = httpx.ASGITransport(app=app)  # type: ignore[arg-type]
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client, container, fake_llm
    app.state.container = None
    await container.close()


async def register_and_login(client, email: str | None = None, password: str = "Sup3rSecretPass!") -> tuple[str, str]:
    """Returns (user_id, token)."""
    email = email or f"user-{uuid.uuid4().hex[:10]}@example.com"
    r = await client.post("/api/v1/auth/register", json={"email": email, "password": password})
    assert r.status_code == 201, r.text
    r = await client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, r.text
    return email, r.json()["access_token"]


async def upload_pdf(client, token: str, content: bytes, filename: str = "test.pdf") -> dict:
    r = await client.post(
        "/api/v1/documents",
        headers=auth_headers(token),
        files={"file": (filename, content, "application/pdf")},
    )
    assert r.status_code == 202, r.text
    return r.json()


async def drain_worker(container) -> int:
    """Run pending ingestion jobs to completion (test-only helper)."""
    return await container.worker.drain_once()
