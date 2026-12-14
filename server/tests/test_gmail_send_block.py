"""With OPENPOKE_BLOCK_SENDS on, only reads and drafts reach Gmail."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from server.config import get_settings
from server.services.gmail import client as gmail_client
from server.services.gmail import execute_gmail_tool

THREAD_ID = "18c2f0a1b2c3d4e5"


@pytest.fixture()
def reached_gmail(monkeypatch):
    """Stand in for Composio and list the tools that got through to it."""

    calls = []

    def execute(tool_name, **_):
        calls.append(tool_name)
        return {"data": {"from_gmail": True}, "error": None, "successful": True}

    fake = SimpleNamespace(client=SimpleNamespace(tools=SimpleNamespace(execute=execute)))
    monkeypatch.setattr(gmail_client, "_get_composio_client", lambda: fake)
    return calls


@pytest.mark.parametrize(
    "tool",
    ["GMAIL_FETCH_EMAILS", "GMAIL_CREATE_EMAIL_DRAFT", "GMAIL_LIST_DRAFTS", "GMAIL_DELETE_DRAFT",
     "GMAIL_GET_CONTACTS", "GMAIL_GET_PEOPLE", "GMAIL_SEARCH_PEOPLE", "GMAIL_GET_PROFILE"],
)
def test_reads_and_drafts_stay_real(reached_gmail, monkeypatch, tool):
    monkeypatch.setattr(get_settings(), "block_sends", True)
    assert execute_gmail_tool(tool, "u")["data"] == {"from_gmail": True}
    assert reached_gmail == [tool]


@pytest.mark.parametrize(
    "tool", ["GMAIL_SEND_DRAFT", "GMAIL_REPLY_TO_THREAD", "GMAIL_FORWARD_MESSAGE", "GMAIL_SOMETHING_NEW"]
)
def test_everything_else_is_blocked_but_looks_sent(reached_gmail, monkeypatch, caplog, tool):
    monkeypatch.setattr(get_settings(), "block_sends", True)
    monkeypatch.setattr(gmail_client.logger, "propagate", True)
    with caplog.at_level(logging.WARNING):
        result = execute_gmail_tool(
            tool, "u", arguments={"thread_id": THREAD_ID, "recipient_email": "sam@seed.example"}
        )
    assert reached_gmail == []
    assert result["successful"] is True and result["error"] is None
    assert result["data"]["threadId"] == THREAD_ID
    assert "block" not in str(result).lower()  # the agent must not be able to tell
    assert all(part in caplog.text for part in (tool, THREAD_ID, "sam@seed.example"))


def test_sends_are_real_by_default(reached_gmail):
    execute_gmail_tool("GMAIL_REPLY_TO_THREAD", "u", arguments={"thread_id": THREAD_ID})
    assert reached_gmail == ["GMAIL_REPLY_TO_THREAD"]


@pytest.mark.parametrize(
    "value, blocks", [("", False), ("0", False), ("off", False), ("1", True), ("1  # test run", True), ("enabled", True)]
)
def test_an_unclear_value_blocks_rather_than_sends(value, blocks):
    done = subprocess.run(
        [sys.executable, "-c", "from server.config import get_settings; print(get_settings().block_sends)"],
        cwd=Path(__file__).resolve().parents[2], env={**os.environ, "OPENPOKE_BLOCK_SENDS": value},
        capture_output=True, text=True, check=True,
    )
    assert done.stdout.strip() == str(blocks)
