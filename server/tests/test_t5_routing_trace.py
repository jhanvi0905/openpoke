"""T5 traces carry the app's routing fields under the app's names, and say which version and list were tested."""

import json

import pytest

from server.config import get_settings
from test_agent_search_experiment import read, router  # noqa: F401
from test_t5_run import GREET, OWNER, PICK, run, script, search  # noqa: F401
from test_tracing import _by_name, _meta, exporter  # noqa: F401

TAGS = "langfuse.trace.tags"
UNLISTED = "Alex Chen catering"  # owner of Q16, which the short list misses at 1,000 agents
QUERY = search("bangalore flight booking")


def pick(agent):
    return "send_message_to_agent", {"agent_name": agent, "instructions": "Go."}


@pytest.fixture()
def traced(exporter, run, router, tmp_path):  # noqa: F811
    """Returns a function that routes one query with a scripted router; gives its t5.routing span and all spans."""

    def start(mode, *calls, query="Q18", size=100):
        router.reply = script(*calls)
        run("--arm", "new", "--sizes", size, "--seeds", 1, "--ids", query, "--roster", mode,
            "--out", tmp_path / "t5.csv")
        exporter[1].flush()
        spans = exporter[0].get_finished_spans()
        [routing] = _by_name(spans)["t5.routing"]
        return routing, spans

    return start


@pytest.mark.parametrize("mode, listed", [("full", 100), ("shortlist", 10)])
def test_a_trace_says_which_version_and_list_ran_and_what_was_listed(traced, mode, listed):
    routing, spans = traced(mode, GREET, PICK)

    for span in spans:
        assert {"arm:new", f"roster:{mode}"} <= set(span.attributes[TAGS])
    assert (_meta(routing, "router_roster"), _meta(routing, "roster_size")) == (mode, 100)
    assert len(_meta(routing, "roster_names_shown")) == listed
    assert _meta(routing, "roster_tokens_est") > 0
    assert (_meta(routing, "search_count"), _meta(routing, "searches")) == (0, [])


@pytest.mark.parametrize("mode, calls, decision, seen", [
    ("full", [GREET, pick("flight to bangalore!")], "reuse", "listed"),
    ("full", [GREET, pick("Trip south PNR lookup")], "create", "new_agent"),
    ("shortlist", [search("catering"), pick(UNLISTED.upper())], "reuse", "found_by_search"),
    ("shortlist", [GREET, pick(UNLISTED)], "reuse", "never_shown"),
    ("shortlist", [QUERY, pick("Trip south PNR lookup")], "create", "new_agent"),
])
def test_a_trace_says_whether_the_chosen_agent_had_been_shown(traced, mode, calls, decision, seen):
    routing, _ = traced(mode, *calls, query="Q16", size=1000)
    [dispatch] = _meta(routing, "dispatches")
    assert dispatch == {"requested_name": calls[-1][1]["agent_name"], "decision": decision, "chosen_agent_seen": seen}
    # As on the app's route.send_message_to_agent span, so one filter covers both.
    assert (_meta(routing, "decision"), _meta(routing, "chosen_agent_seen")) == (decision, seen)


def test_searches_are_sent_with_their_synthetic_queries(traced):
    routing, _ = traced("shortlist", QUERY, search("zebra"), PICK)
    first, second = _meta(routing, "searches")
    assert _meta(routing, "search_count") == 2
    assert (first["query"], first["success"], first["agents_found"][0]) == ("bangalore flight booking", True, OWNER)
    assert second == {"query": "zebra", "success": True, "agents_found": []}


def test_no_dispatch_leaves_the_choice_empty(traced):
    routing, _ = traced("shortlist", GREET)
    assert _meta(routing, "dispatches") == []
    assert _meta(routing, "decision") is None


@pytest.mark.parametrize("mode", ["full", "shortlist"])
def test_broken_tracing_never_loses_a_paid_answer(traced, exporter, router, tmp_path, monkeypatch, mode):  # noqa: F811
    from evals import run_t5

    def broken(*_, **__):
        raise RuntimeError("tracing is broken")

    monkeypatch.setattr(exporter[1], "create_score", broken)
    monkeypatch.setattr("server.agents.interaction_agent.tools.chosen_agent_seen", broken)
    traced(mode, GREET, PICK)

    [row] = read(tmp_path / "t5.csv")
    assert (row["outcome"], row["error"]) == ("correct", "")
