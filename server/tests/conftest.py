"""Point the app at a throwaway data directory before anything imports it.

Importing ``server`` opens several stores straight away, so a fixture would be
too late. This directory must therefore stay a plain folder: with an
``__init__.py`` pytest would import ``server`` before running this file.
Blank Langfuse keys keep tests from ever sending to the project in ``.env``; the
blank OpenRouter key stops any LLM call a test forgot to replace; the other
blanks make tests run on the defaults, whatever ``.env`` says. ROUTER_ROSTER and
ROUTER_SEARCH can still be set in the shell. Tests rank by BM25 unless they set
another method, so they never load the embedding model (the app's default).
"""

import os
import sys
import tempfile
from pathlib import Path

os.environ["OPENPOKE_DATA_DIR"] = tempfile.mkdtemp(prefix="openpoke-tests-")
for _name in (
    "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "OPENROUTER_API_KEY", "OPENPOKE_TRACE_CONTENT", "OPENPOKE_VARIANT",
    "OPENPOKE_REPEAT", "OPENPOKE_SEED",
    "OPENPOKE_BLOCK_SENDS", "OPENROUTER_BASE_URL", "OPENPOKE_INTERACTION_MODEL", "OPENPOKE_EXECUTION_MODEL",
):
    os.environ[_name] = ""
os.environ.setdefault("ROUTER_ROSTER", "")
os.environ.setdefault("ROUTER_SEARCH", "bm25")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest  # noqa: E402  (the environment above must be set first)


@pytest.fixture()
def agent_stores(tmp_path, monkeypatch):
    """Point the roster and the agent logs at ``tmp_path``; returns a function that (re)loads them."""
    from server.services.execution import log_store, roster

    directory = tmp_path / "execution_agents"

    def load():
        monkeypatch.setattr(roster, "_agent_roster", roster.AgentRoster(directory / "roster.json"))
        monkeypatch.setattr(log_store, "_execution_agent_logs", log_store.ExecutionAgentLogStore(directory))
        return directory

    directory.mkdir()
    load()
    return load


@pytest.fixture()
def no_execution(monkeypatch):
    """Let dispatches go through without running any agent."""
    from server.agents.execution_agent.runtime import ExecutionResult
    from server.agents.interaction_agent import tools

    async def skip(agent_name, instructions, **_):
        return ExecutionResult(agent_name=agent_name, success=True, response="")

    monkeypatch.setattr(tools._EXECUTION_BATCH_MANAGER, "execute_agent", skip)


@pytest.fixture()
def sent_prompts(monkeypatch):
    """Answer every LLM call with plain text; returns the (system, messages) pairs that were sent."""
    from server.config import get_settings
    from server.openrouter_client import client

    sent = []

    async def answer(*, system, messages, **_):
        sent.append((system or "", [dict(message) for message in messages]))
        return {"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]}

    monkeypatch.setattr(client, "_post_chat_completion", answer)
    monkeypatch.setattr(get_settings(), "openrouter_api_key", "test-key")
    return sent


def pytest_configure(config):
    # The eval tests run `evals.run` through runpy after importing it, which warns once per call.
    # It is harmless (PR #25, "Known limits"), and 100 copies hid the real result.
    config.addinivalue_line(
        "filterwarnings", "ignore:'evals.run' found in sys.modules:RuntimeWarning")
