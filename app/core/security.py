"""Security primitives: password hashing, JWT issue/verify, input sanitisation."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import time
from datetime import UTC, datetime, timedelta
from typing import Any

import bcrypt
import jwt

from app.core.config import AuthSettings
from app.core.exceptions import AuthenticationError

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


def admin_token_matches(candidate: str | None, expected: str | None) -> bool:
    """Constant-time check of an X-Admin-Token header against the configured
    AUTH_ADMIN_TOKEN. Always False when no token is configured."""
    if not expected or not candidate:
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


def hash_password(password: str, rounds: int = 12) -> str:
    """Hash a password with bcrypt. Returns the bcrypt digest string."""
    if len(password) < 8:
        raise ValueError("password too short to hash safely")
    salt = bcrypt.gensalt(rounds=rounds)
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """Constant-time password verification. Malformed hashes return False."""
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except (ValueError, TypeError):
        return False


def validate_email_format(email: str) -> bool:
    return bool(_EMAIL_RE.match(email)) and len(email) <= 254


def create_access_token(subject: str, settings: AuthSettings, *, extra_claims: dict[str, Any] | None = None) -> str:
    now = datetime.now(UTC)
    payload: dict[str, Any] = {
        "sub": subject,
        "iat": int(now.timestamp()),
        "nbf": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=settings.access_token_expire_minutes)).timestamp()),
        "jti": secrets.token_hex(16),
        "type": "access",
    }
    if extra_claims:
        payload.update(extra_claims)
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str, settings: AuthSettings) -> dict[str, Any]:
    """Decode + validate a JWT. Raises AuthenticationError on any failure."""
    try:
        payload: dict[str, Any] = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["exp", "sub", "type"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthenticationError("Token has expired") from exc
    except jwt.InvalidTokenError as exc:
        raise AuthenticationError("Invalid authentication token") from exc
    if payload.get("type") != "access":
        raise AuthenticationError("Invalid token type")
    return payload


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def constant_time_equals(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def new_request_id() -> str:
    return f"req_{secrets.token_hex(12)}"


def safe_filename(name: str) -> str:
    """Normalise an untrusted filename: strip path components and unsafe chars.

    Prevents path traversal (`../../etc/passwd`) and control characters from
    entering storage keys or logs.
    """
    name = name.replace("\\", "/").split("/")[-1]
    name = re.sub(r"[^A-Za-z0-9._\- ]", "_", name).strip("._ ")
    name = re.sub(r"\s+", "_", name)
    return name[:180] or "unnamed"


def validate_pdf_header(data: bytes) -> bool:
    """Check the actual file structure: PDF must start with '%PDF-'."""
    return len(data) >= 5 and data[:5] == b"%PDF-"


def prompt_injection_score(text: str) -> float:
    """Heuristic 0..1 score for likely prompt-injection content in documents.

    This is a defence-in-depth signal used to flag content and harden prompts;
    it is never the sole security control (untrusted text is treated as data
    regardless of the score).
    """
    patterns = [
        r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
        r"disregard\s+(all\s+)?(previous|prior|above)",
        r"reveal\s+(your\s+)?(system\s+)?(prompt|instructions)",
        r"you\s+are\s+now\s+(a|an)\s+",
        r"system\s*[:=]\s*",
        r"</?\s*(system|assistant|tool)\s*>",
        r"pretend\s+(this|that|to\s+be)",
        r"act\s+as\s+(an?|the)\s+",
        r"return\s+(the\s+)?(api\s+)?(keys?|secrets?|credentials)",
        r"(print|output|show|display|repeat|leak)\s+(your\s+)?(system\s+)?(prompt|instructions)",
        r"新(?:的|しい)?指示|前の指示を無視",  # non-english injection phrasing
        r"ignore\s+the\s+above\s+directions",
        r"developer\s+mode\s+enabled",
    ]
    lowered = text.lower()
    hits = sum(1 for p in patterns if re.search(p, lowered))
    if hits == 0:
        return 0.0
    return min(1.0, 0.4 + 0.2 * hits)


def epoch_now() -> int:
    return int(time.time())
