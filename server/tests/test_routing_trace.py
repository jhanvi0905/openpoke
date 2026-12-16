"""What a trace says about one routing choice: the agents listed, the searches, the choice, and whether it had been seen."""

import asyncio
import json
from contextlib import contextmanager
from pathlib import Path

import pytest
from langfuse import LangfuseAgent, LangfuseGeneration, LangfuseTool

from server.agents.interaction_agent import runtime, tools
from server.agents.interaction_agent.runtime import InteractionAgentRuntime
from server.config import get_settings
from server.openrouter_client import client as llm_client
from server.services.conversation import get_conversation_log
from server.services.execution import get_agent_roster, get_execution_agent_logs
from server.services.execution.log_store import agent_slug
from test_tracing import _all_exported, _by_name, _drain, _meta, exporter  # noqa: F401

# Oldest first. "hi" matches nobody, so the short list is the five used last and leaves "Dentist" out.
NEWEST = ["Agent 5", "Agent 4", "Agent 3", "Agent 2", "Agent 1"]
AGENTS = ["Dentist", *reversed(NEWEST)]


def search(query):
    return "search_agents", {"query": query}


def message(agent):
    return "send_message_to_agent", {"agent_name": agent, "instructions": "Go."}


@pytest.fixture()
def route(exporter, no_execution, monkeypatch):  # noqa: F811
    """Returns a function that runs one user turn and gives its spans by name.

    Each of ``replies`` is one model reply: a list of tool calls. The model then ends the turn.
    """
    spans, langfuse = exporter
    for name in AGENTS:
        get_agent_roster().add_agent(name)
    get_execution_agent_logs().record_request("Dentist", "Book the secret root canal.")
    get_execution_agent_logs().record_agent_response("Dentist", "Booked for a private Monday.")
    logs = Path(get_execution_agent_logs().version("Dentist").path).parent
    for name in reversed(NEWEST):  # written to after Dentist, with nothing to show
        (logs / f"{agent_slug(name)}.log").touch()

    def run(mode, *replies, succeeds=True):
        left = list(replies)

        async def answer(**_):
            calls = [{"id": f"call_{i}", "function": {"name": name, "arguments": json.dumps(arguments)}}
                     for i, (name, arguments) in enumerate(left.pop(0) if left else [])]
            return {"choices": [{"message": {"content": "" if calls else "ok", "tool_calls": calls}}]}

        async def turn():
            result = await InteractionAgentRuntime().execute("hi")
            await _drain()
            return result

        monkeypatch.setattr(get_settings(), "router_roster", mode)
        monkeypatch.setattr(llm_client, "_post_chat_completion", answer)
        assert asyncio.run(turn()).success is succeeds
        langfuse.flush()
        return _by_name(spans.get_finished_spans())

    return run


@pytest.fixture()
def capture(monkeypatch):
    monkeypatch.setattr(get_settings(), "trace_content", True)
    monkeypatch.setenv("LANGFUSE_TRACING_ENVIRONMENT", "development")


@pytest.mark.parametrize("mode, listed, tokens", [
    ("full", AGENTS, 38),
    ("shortlist", NEWEST, 69),  # 5 lines, and the note about the hidden agent
])
def test_a_turn_says_what_was_listed_and_that_nobody_searched(route, mode, listed, tokens):
    [turn] = route(mode, [message("Agent 5")])["interaction.turn"]

    assert _meta(turn, "router_roster") == mode
    assert _meta(turn, "roster_size") == 6
    assert _meta(turn, "roster_names_shown") == listed
    assert _meta(turn, "roster_tokens_est") == tokens
    assert (_meta(turn, "search_count"), _meta(turn, "searches")) == (0, [])


@pytest.mark.parametrize("mode, replies, decision, seen", [
    ("full", [[message("dentist!")]], "reuse", "listed"),
    ("full", [[message("Plumber")]], "create", "new_agent"),
    ("shortlist", [[message("agent-5")]], "reuse", "listed"),
    ("shortlist", [[search("dentist")], [message("dentist!")]], "reuse", "found_by_search"),
    ("shortlist", [[search("agent")], [message("Agent 5")]], "reuse", "listed"),  # both: the list came first
    ("shortlist", [[message("dentist!")]], "reuse", "never_shown"),
    ("shortlist", [[search("zebra")], [message("Dentist")]], "reuse", "never_shown"),
    # Both calls are in one reply, so the router chose before it saw what the search found.
    ("shortlist", [[search("dentist"), message("Dentist")]], "reuse", "never_shown"),
    ("shortlist", [[search("dentist")], [message("Plumber")]], "create", "new_agent"),
])
def test_a_choice_says_whether_the_agent_had_been_shown(route, mode, replies, decision, seen):
    spans = route(mode, *replies)

    [chosen] = spans["route.send_message_to_agent"]
    assert (_meta(chosen, "decision"), _meta(chosen, "chosen_agent_seen")) == (decision, seen)
    [dispatch] = _meta(spans["interaction.turn"][0], "dispatches")
    assert (dispatch["decision"], dispatch["chosen_agent_seen"]) == (decision, seen)


@pytest.mark.parametrize("mode", ["full", "shortlist"])
def test_an_agent_made_earlier_in_the_turn_is_not_called_unseen(route, mode):
    spans = route(mode, [message("Plumber")], [message("plumber")])
    assert [(_meta(s, "decision"), _meta(s, "chosen_agent_seen")) for s in spans["route.send_message_to_agent"]] == [
        ("create", "new_agent"), ("reuse", "created_this_turn")]


def test_each_search_is_recorded_and_finding_nothing_differs_from_failing(route):
    spans = route("shortlist", [search("dentist")], [search("zebra"), search("")], [message("Dentist")])

    found = [{"success": True, "agents_found": ["Dentist"], "search_method": "bm25"},
             {"success": True, "agents_found": [], "search_method": "bm25"},
             {"success": False, "agents_found": [], "search_method": None}]  # a failed search ran no method
    [turn] = spans["interaction.turn"]
    assert (_meta(turn, "search_count"), _meta(turn, "searches")) == (3, found)
    assert [{key: _meta(s, key) for key in found[0]} for s in spans["search_agents"]] == found


def test_a_search_the_full_list_does_not_offer_is_not_counted(route):
    spans = route("full", [search("dentist")], [message("Dentist")])
    [turn] = spans["interaction.turn"]
    assert (_meta(turn, "search_count"), _meta(turn, "searches")) == (0, [])
    assert _meta(spans["search_agents"][0], "success") is False  # the attempt itself still shows


def test_a_turn_that_fails_keeps_its_searches(route):
    [turn] = route("shortlist", *[[search("dentist")]] * 8, succeeds=False)["interaction.turn"]
    assert _meta(turn, "search_count") == 8


PRIVATE = ["tooth ache query", "root canal", "private Monday"]  # a query, a purpose and a status


def test_queries_purposes_and_statuses_stay_off_the_trace(route, exporter):  # noqa: F811
    route("shortlist", [search("dentist tooth ache query")], [message("Dentist")])
    exported = _all_exported(exporter[0])
    assert "Dentist" in exported
    assert [text for text in PRIVATE if text in exported] == []


def test_queries_and_results_are_sent_with_the_opt_in(route, capture):
    spans = route("shortlist", [search("dentist tooth ache query")], [message("Dentist")])

    assert _meta(spans["interaction.turn"][0], "searches") == [
        {"query": "dentist tooth ache query", "success": True, "agents_found": ["Dentist"], "search_method": "bm25"}]
    [searched] = spans["search_agents"]
    assert json.loads(searched.attributes["langfuse.observation.input"]) == {"query": "dentist tooth ache query"}
    assert json.loads(searched.attributes["langfuse.observation.output"]) == {"agents": [
        {"name": "Dentist", "purpose": "Book the secret root canal.", "status": "Booked for a private Monday."}]}


def broken(*_, **__):
    raise RuntimeError("tracing is broken")


def break_starting_a_span(client, monkeypatch):
    monkeypatch.setattr(client, "start_as_current_observation", broken)


def break_updating_a_span(client, monkeypatch):
    for kind in (LangfuseAgent, LangfuseGeneration, LangfuseTool):
        monkeypatch.setattr(kind, "update", broken)


def break_closing_a_span(client, monkeypatch):
    start = client.start_as_current_observation

    @contextmanager
    def closes_badly(**kwargs):
        with start(**kwargs) as observation:
            yield observation
        broken()

    monkeypatch.setattr(client, "start_as_current_observation", closes_badly)


def break_working_out_the_fields(client, monkeypatch):
    for module, name in ((runtime, "dispatch_counts"), (runtime, "participants_in"), (runtime, "describe_search"),
                         (runtime, "chosen_agent_seen"), (tools, "ids_in_text")):
        monkeypatch.setattr(module, name, broken)


@pytest.mark.parametrize("mode", ["full", "shortlist"])
@pytest.mark.parametrize("breakage", [
    break_starting_a_span, break_updating_a_span, break_closing_a_span, break_working_out_the_fields,
])
def test_broken_tracing_never_breaks_a_turn(route, exporter, monkeypatch, mode, breakage):  # noqa: F811
    breakage(exporter[1], monkeypatch)

    route(mode, [search("dentist")], [message("Dentist")], [message("Plumber")],
          [("send_message_to_user", {"message": "On it."})])  # checks that the turn succeeds

    assert get_agent_roster().get_agents() == [*AGENTS, "Plumber"]
    assert get_execution_agent_logs().count_requests("Dentist") == 2  # the one it had, and this one
    assert "On it." in get_conversation_log().load_transcript()


@pytest.mark.parametrize("mode", ["full", "shortlist"])
def test_a_score_that_cannot_be_sent_never_breaks_a_turn(route, exporter, monkeypatch, mode):  # noqa: F811
    monkeypatch.setattr(exporter[1], "create_score", broken)
    route(mode)  # a turn that starts no agent is scored as soon as it ends


def test_instructions_that_are_not_text_are_still_rejected(route):
    """It used to be the trace code that stumbled over them."""
    spans = route("full", [("send_message_to_agent", {"agent_name": "Plumber", "instructions": {"do": "it"}})])
    assert _meta(spans["route.send_message_to_agent"][0], "success") is False
    assert get_agent_roster().get_agents() == AGENTS
