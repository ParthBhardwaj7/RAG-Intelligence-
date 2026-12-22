"""Admin routes run end to end (they used a container attribute that did not exist)."""

from __future__ import annotations

import os

import pytest

from tests.conftest import auth_headers, register_and_login

pytestmark = pytest.mark.e2e


class TestAdminRoutes:
    async def test_reconcile_and_dlq_replay_with_admin_token(self, api_app):
        client, _container, _llm = api_app
        _, token = await register_and_login(client)
        headers = {**auth_headers(token), "X-Admin-Token": os.environ["AUTH_ADMIN_TOKEN"]}

        reconcile = await client.post("/api/v1/admin/reconcile", headers=headers)
        assert reconcile.status_code == 200, reconcile.text
        assert reconcile.json()["stuck_documents_evaluated"] >= 0

        replay = await client.post("/api/v1/admin/dlq/replay", headers=headers)
        assert replay.status_code == 200, replay.text
        assert replay.json()["replayed_count"] >= 0

    async def test_admin_routes_reject_unknown_token(self, api_app):
        client, _container, _llm = api_app
        _, token = await register_and_login(client)
        headers = {**auth_headers(token), "X-Admin-Token": "super-admin-secret-token"}
        r = await client.post("/api/v1/admin/dlq/replay", headers=headers)
        assert r.status_code == 403
