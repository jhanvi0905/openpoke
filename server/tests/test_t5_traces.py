"""What a T5 run sends to Langfuse, so the dashboard can split and filter it."""

import argparse
import asyncio
import csv
import json
import os

import pytest

from server import observability
from server.config import get_settings
from server.openrouter_client import client as llm_client
from server.services.execution import get_execution_agent_logs, log_store, roster
from test_tracing import exporter  # noqa: F401  (in-memory Langfuse client)

TRACE_TAGS, TRACE_NAME = "langfuse.trace.tags", "langfuse.trace.name"


@pytest.fixture()
def run_query(exporter, monkeypatch, tmp_path):  # noqa: F811
    """Run one T5 query against a router that greets the user, then picks ``agent``."""
    environ = dict(os.environ)
    from evals import run_t5  # sets environment variables for its own process when imported

    os.environ.clear()
    os.environ.update(environ)
    spans, langfuse = exporter
    settings = get_settings()
    for name in ("variant", "repeat", "seed"):  # the run overwrites these; put them back afterwards
        monkeypatch.setattr(settings, name, getattr(settings, name))
    monkeypatch.setattr(roster, "_agent_roster", roster._agent_roster)
    monkeypatch.setattr(log_store, "_execution_agent_logs", log_store._execution_agent_logs)

    def run(query_id, agent, size=100):
        agents_shown = None
        replies = iter([("send_message_to_user", {"message": "On it."}),
                        ("send_message_to_agent", {"agent_name": agent, "instructions": "Go."})])

        async def answer(messages, **_):
            nonlocal agents_shown
            agents_shown = messages[0]["content"].count("<agent ")
            name, arguments = next(replies)
            call = {"id": f"call_{name}", "function": {"name": name, "arguments": json.dumps(arguments)}}
            return {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [call]}}]}

        monkeypatch.setattr(llm_client, "_post_chat_completion", answer)
        asyncio.run(run_t5.main(argparse.Namespace(
            arm="baseline", sizes=[size], repeats=1, ids=[query_id], out=tmp_path / "t5.csv")))
        langfuse.flush()
        return spans.get_finished_spans(), langfuse.scores, agents_shown

    return run


def test_a_routing_is_one_trace_tagged_with_arm_world_and_kind(run_query):
    spans, _, _ = run_query("Q18", "Flight to Bangalore")

    assert len({span.context.trace_id for span in spans}) == 1
    assert sum(span.name == "llm.interaction" for span in spans) == 2
    for span in spans:
        assert span.attributes[TRACE_NAME] == "t5-routing"
        assert {"arm:baseline", "world:100", "kind:paraphrase"} <= set(span.attributes[TRACE_TAGS])


@pytest.mark.parametrize("query_id, agent, correct, duplicate", [
    ("Q18", "Flight to Bangalore", 1, 0),
    ("Q18", "Trip south PNR lookup", 0, 1),  # a new agent, although one already handles this
    ("Q18", "Meera invoice 4821", 0, 0),
    ("N01", "Meera Q2 pricing summary", 1, 0),  # no agent handles this, so a new one is right
    ("N01", "Meera invoice 4821", 0, 0),
])
def test_each_trace_is_scored(run_query, query_id, agent, correct, duplicate):
    spans, scores, agents_shown = run_query(query_id, agent)

    assert {score["name"]: score["value"] for score in scores} == {
        "routing_correct": correct, "duplicate_agent": duplicate, "active_agents_count": agents_shown}
    assert {score["trace_id"] for score in scores} == {format(spans[0].context.trace_id, "032x")}
    assert {score["data_type"] for score in scores} == {"NUMERIC"}  # so charts can average them


def test_a_failure_shows_the_query_its_owner_and_the_choice(run_query):
    spans, _, _ = run_query("Q18", "Trip south PNR lookup")

    [routing] = [span for span in spans if span.name == "t5.routing"]
    assert "What's the PNR for my trip south next week?" in routing.attributes["langfuse.observation.input"]
    assert json.loads(routing.attributes["langfuse.observation.output"]) == {
        "should_pick": "Flight to Bangalore", "picked": "Trip south PNR lookup", "outcome": "duplicate"}


def test_results_are_unaffected_when_langfuse_cannot_start(run_query, tmp_path):
    observability.set_langfuse_client(observability._NoopLangfuse())

    run_query("Q18", "Flight to Bangalore")

    [row] = csv.DictReader((tmp_path / "t5.csv").open(encoding="utf-8"))
    assert (row["outcome"], row["error"]) == ("correct", "")


def test_the_router_prompt_can_use_what_each_agent_has_done(run_query):
    """A prompt that shows agents' tasks must find them, or T5 would score it on blanks."""
    run_query("Q18", "Flight to Bangalore")

    assert "Bangalore flight" in get_execution_agent_logs().load_transcript("Flight to Bangalore")
