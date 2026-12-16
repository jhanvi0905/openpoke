"""T1: an execution agent's prompt must stay bounded as its past grows, keep short histories whole, and not repeat the current request."""

import asyncio

import pytest

from eval_helpers import T1
from server.agents.execution_agent.runtime import ExecutionAgentRuntime
from server.services.execution import get_execution_agent_logs

NAME = "Nital project budget reply"
CURRENT = "Ask Nital for the travel line as well."


@pytest.fixture()
def prompt_after(agent_stores, sent_prompts):
    """Returns a function giving the full prompt sent after ``count`` past requests."""

    def build(count: int) -> str:
        logs = get_execution_agent_logs()
        logs.clear_all()
        for i in range(count):  # every past request has the same length
            logs.record_request(NAME, f"Past request {i:03d}: change the second line of the draft.")
            logs.record_action(NAME, f"Calling gmail_create_draft with: draft {i:03d}")
            logs.record_tool_response(NAME, "gmail_create_draft", f"draft {i:03d} saved")
            logs.record_agent_response(NAME, f"Draft {i:03d} is ready for review.")
        logs.record_request(NAME, CURRENT)  # the app logs a request before running it
        sent_prompts.clear()
        assert asyncio.run(ExecutionAgentRuntime(NAME).execute(CURRENT)).success
        system, messages = sent_prompts[0]
        return "\n".join([system, *(message["content"] for message in messages)])

    return build


def test_prompt_stays_bounded_as_history_grows(prompt_after):
    sizes = {count: len(prompt_after(count)) for count in (50, 500)}
    ratio = sizes[500] / sizes[50]
    assert ratio <= T1["growth_ratio_n500_over_n50_max"], f"prompt characters by past requests: {sizes}"


def test_short_histories_are_shown_in_full(prompt_after):
    """Keeps a bound from passing by dropping history: the first turn's draft is still there."""
    assert "draft 000 saved" in prompt_after(T1["every_turn_shown_up_to"])


@pytest.mark.parametrize("count", [5, 20, 50])
def test_current_request_appears_once(prompt_after, count):
    assert (prompt_after(count).count(CURRENT) > 1) == T1["current_request_duplicated"]
    assert CURRENT in prompt_after(count)


def test_requests_not_yet_run_are_left_out(agent_stores, sent_prompts):
    """Requests are logged when dispatched, so one dispatched in the same turn is already in the log."""
    other = "Then send the final version to Nital."
    logs = get_execution_agent_logs()
    logs.record_request(NAME, CURRENT)
    logs.record_request(NAME, other)
    assert asyncio.run(ExecutionAgentRuntime(NAME).execute(CURRENT)).success
    system, messages = sent_prompts[0]
    prompt = "\n".join([system, *(message["content"] for message in messages)])
    assert prompt.count(CURRENT) == 1
    assert other not in prompt
