"""Connecting Gmail asks Composio for a Connect Link."""

from __future__ import annotations

import json
from types import SimpleNamespace

from server.config import get_settings
from server.models import GmailConnectPayload
from server.services.gmail import client as gmail_client
from server.services.gmail import initiate_connect


class RetiredEndpoint(Exception):
    """What Composio raises for the old connect call on managed OAuth configs."""


def test_connect_returns_composio_link_for_the_user(monkeypatch):
    def initiate(**_):
        raise RetiredEndpoint("Creating connections on this endpoint is no longer supported.")

    def link(user_id, auth_config_id, **_):
        return SimpleNamespace(id=f"req-{user_id}-{auth_config_id}", redirect_url="https://connect.example/abc")

    fake = SimpleNamespace(connected_accounts=SimpleNamespace(initiate=initiate, link=link))
    monkeypatch.setattr(gmail_client, "_get_composio_client", lambda *_: fake)

    response = initiate_connect(GmailConnectPayload(user_id="u1", auth_config_id="ac1"), get_settings())

    assert response.status_code == 200
    assert json.loads(response.body) == {
        "ok": True,
        "redirect_url": "https://connect.example/abc",
        "connection_request_id": "req-u1-ac1",
        "user_id": "u1",
    }
