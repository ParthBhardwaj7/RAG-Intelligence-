"""Stable identity for an embedding configuration.

Cache keys and Chroma collection names include this so vectors from different
models or dimensions are never reused together.
"""

from __future__ import annotations

import hashlib


def embedding_fingerprint(model_name: str, dimensions: int) -> str:
    raw = f"{model_name}:{dimensions}".encode()
    return hashlib.sha256(raw).hexdigest()[:8]
