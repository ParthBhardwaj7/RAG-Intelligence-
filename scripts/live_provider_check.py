"""One live Groq + Langfuse check. Prints a summary and never prints secrets."""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path

from app.core.config import reset_settings_cache


async def main() -> None:
    reset_settings_cache()
    from app.api.deps import build_container
    from app.core.config import get_settings

    settings = get_settings()
    container = build_container(settings)
    pdf = Path("web/e2e/fixtures/sample.pdf").read_bytes()
    email = f"live-{uuid.uuid4().hex[:8]}@example.com"
    password = "Sup3rSecretPass!"  # noqa: S105 - throwaway local account, not a credential store
    try:
        user = await container.auth_service.register(email, password)
        uploaded = await container.document_service.upload(
            user_id=user.id,
            filename="sample.pdf",
            content=pdf,
            content_type="application/pdf",
        )
        await container.worker.drain_once()
        document, _job = await container.document_service.get_for_user(user.id, uploaded.document_id)
        grounded = await container.query_service.ask(
            user_id=user.id,
            query="What revenue figure does the document mention?",
            document_ids=[uploaded.document_id],
            top_k=5,
        )
        repeated = await container.query_service.ask(
            user_id=user.id,
            query="What revenue figure does the document mention?",
            document_ids=[uploaded.document_id],
            top_k=5,
        )
        absent = await container.query_service.ask(
            user_id=user.id,
            query="What is the company's patent number for a fusion reactor?",
            document_ids=[uploaded.document_id],
            top_k=5,
        )
        print("llm_provider", settings.llm.provider)
        print("resolved_model", container.llm.model_name)
        print("embedding_model", container.embedding_provider.model_name)
        print("langfuse_configured", bool(settings.langfuse.public_key and settings.langfuse.secret_key))
        print("document_status", document.status.value)
        print("grounded_cache", grounded.cache_hit)
        print("grounded_sources", len(grounded.sources))
        print("grounded_cost", grounded.metadata.get("estimated_cost_usd"))
        print("grounded_trace", grounded.trace_id)
        def ascii_text(value: str, limit: int) -> str:
            return value.replace("\n", " ").encode("ascii", "replace").decode("ascii")[:limit]

        print("grounded_answer", ascii_text(grounded.answer, 400))
        print("repeat_cache", repeated.cache_hit)
        print("absent_sources", len(absent.sources))
        print("absent_answer", ascii_text(absent.answer, 300))
    finally:
        await container.close()


if __name__ == "__main__":
    asyncio.run(main())
