"""X-Admin-Token is checked against configuration, never a hard-coded string."""

from __future__ import annotations

import uuid

import pytest

from app.core.exceptions import AuthorizationError
from app.core.security import admin_token_matches
from app.infrastructure.database.models import User


def test_admin_token_matches_only_the_configured_secret():
    assert admin_token_matches("s3cret-token-value", "s3cret-token-value")
    assert not admin_token_matches("wrong", "s3cret-token-value")
    assert not admin_token_matches(None, "s3cret-token-value")
    assert not admin_token_matches("", "s3cret-token-value")


def test_admin_token_auth_is_disabled_when_unconfigured():
    assert not admin_token_matches("anything", None)
    assert not admin_token_matches("anything", "")
    # The old hard-coded value is not a backdoor any more.
    assert not admin_token_matches("super-admin-secret-token", None)


def test_require_admin_uses_configured_token(monkeypatch):
    from app.api.v1 import admin as admin_module

    class _Auth:
        admin_token = "configured-admin-token-123456"

    class _Settings:
        auth = _Auth()

    monkeypatch.setattr(admin_module, "get_settings", lambda: _Settings())
    user = User(id=uuid.uuid4(), email="u@example.com", password_hash="pwd", is_superuser=False)

    admin_module._require_admin(user, x_admin_token="configured-admin-token-123456")
    with pytest.raises(AuthorizationError):
        admin_module._require_admin(user, x_admin_token="super-admin-secret-token")
    with pytest.raises(AuthorizationError):
        admin_module._require_admin(user, x_admin_token=None)
