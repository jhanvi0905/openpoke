"""One agent per name: spellings that differ only in case, spacing or punctuation reach the stored agent."""

import asyncio
import json

import pytest

from eval_helpers import dispatch
from server.openrouter_client import client as llm_client


@pytest.fixture()
def runs(monkeypatch):
    """Stub execution; returns the agent names that were run, in order."""
    from server.agents.execution_agent.runtime import ExecutionResult
    from server.agents.interaction_agent import tools

    names = []

    async def record(agent_name, instructions, **_):
        names.append(agent_name)
        return ExecutionResult(agent_name=agent_name, success=True, response="")

    monkeypatch.setattr(tools._EXECUTION_BATCH_MANAGER, "execute_agent", record)
    return names


def roster_file(directory):
    return json.loads((directory / "roster.json").read_text(encoding="utf-8"))


def test_another_spelling_reaches_the_stored_agent(agent_stores, runs):
    results = dispatch(["Email to Sam", "EMAIL  to-sam!"])
    assert [r.payload["agent_name"] for r in results] == ["Email to Sam"] * 2
    assert [r.payload["new_agent_created"] for r in results] == [True, False]
    assert runs == ["Email to Sam"] * 2
    directory = agent_stores()
    assert roster_file(directory) == ["Email to Sam"]
    assert (directory / "email-to-sam.log").read_text(encoding="utf-8").count("<agent_request") == 2


@pytest.mark.parametrize("asked, reached", [
    ("email to sam", "email to sam"),  # an exact match wins over an earlier spelling
    ("Email to Sam", "Email to Sam"),
    ("EMAIL TO SAM", "Email to Sam"),  # no exact match: the oldest entry
])
def test_a_roster_with_two_spellings_keeps_both(agent_stores, runs, asked, reached):
    names = ["Budget", "Email to Sam", "email to sam", "Email to Sam"]
    (agent_stores() / "roster.json").write_text(json.dumps(names), encoding="utf-8")
    [result] = dispatch([asked])
    assert (result.payload["agent_name"], result.payload["new_agent_created"]) == (reached, False)
    assert runs == [reached]
    assert roster_file(agent_stores()) == names


def test_similar_but_different_names_stay_separate(agent_stores, runs):
    dispatch(["Email to Sam", "Email to Sam 2", "Emails to Sam"])
    assert roster_file(agent_stores()) == ["Email to Sam", "Email to Sam 2", "Emails to Sam"]


def test_two_spellings_in_one_turn_count_as_one_agent(agent_stores, runs, sent_prompts, monkeypatch):
    from server.agents.interaction_agent.runtime import InteractionAgentRuntime

    async def answer(*, messages, **_):
        if messages[-1]["role"] == "tool":
            return {"choices": [{"message": {"content": "ok"}}]}
        calls = [
            {"id": name, "function": {"name": "send_message_to_agent", "arguments": json.dumps(
                {"agent_name": name, "instructions": "Check this."})}}
            for name in ("Email to Sam", "email to sam!")
        ]
        return {"choices": [{"message": {"content": "", "tool_calls": calls}}]}

    monkeypatch.setattr(llm_client, "_post_chat_completion", answer)

    result = asyncio.run(InteractionAgentRuntime().execute("Email Sam"))
    assert result.success and result.execution_agents_used == 1
    assert roster_file(agent_stores()) == ["Email to Sam"]
