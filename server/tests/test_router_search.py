"""ROUTER_SEARCH: how the short list's matches and search_agents rank agents, and the fall back to BM25.

A stub embedder stands in for the model, so no test loads it.
"""

import asyncio
import os
import subprocess
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from server.config import get_settings
from server.services.execution import get_execution_agent_logs
from server.services.execution import agent_search
from test_router_roster import agents, shortlist, shown, turn  # noqa: F401
from test_routing_trace import message, route  # noqa: F401
from test_routing_trace import search as searching
from test_search_methods import stub_embedder
from test_tracing import _meta, exporter  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("value, method, warned", [
    ("", "bm25", False),
    ("bm25", "bm25", False),
    ("embedding", "embedding", False),
    (" Hybrid ", "hybrid", False),
    ("embeddings", "bm25", True),
])
def test_the_setting_comes_from_the_environment(value, method, warned):
    """In a fresh process, as the server starts, because settings are read at import."""
    done = subprocess.run(
        [sys.executable, "-c", "from server.config import get_settings; print(get_settings().router_search)"],
        cwd=REPO_ROOT, env={**os.environ, "ROUTER_SEARCH": value}, capture_output=True, text=True, check=True)
    assert done.stdout.split() == [method]
    assert ("ROUTER_SEARCH" in done.stderr) == warned


# Shares no word with "Sunday is better": only a ranking by meaning finds it.
WEEKEND = ("Nital weekend plans", "Reply to Nital's weekend email saying Saturday works.", "Sent.")
MEANING = {"weekend": [1.0, 0.0], "Sunday": [0.9, 0.1], "": [0.0, 1.0]}


@pytest.fixture()
def search(monkeypatch):
    """Returns a function that sets ROUTER_SEARCH and puts ``embed`` in the model's place."""

    def use(method, embed=None):
        monkeypatch.setattr(get_settings(), "router_search", method)
        if embed is not None:
            monkeypatch.setattr(agent_search, "_model_embedder", lambda: embed)

    return use


def names(lines):
    return [line.split('"')[1] for line in lines if line.startswith("<agent ")]


@pytest.mark.parametrize("method, listed", [("bm25", False), ("embedding", True), ("hybrid", True)])
def test_the_setting_changes_the_short_list(agents, shortlist, search, method, listed):  # noqa: F811
    agents(WEEKEND, *[(f"Plants {i}", "Water the plants.", "Done.") for i in range(6)])
    search(method, stub_embedder(MEANING))

    assert ("Nital weekend plans" in names(shown("Sunday is better"))) is listed


@pytest.mark.parametrize("method, found", [("bm25", []), ("embedding", ["Nital weekend plans"])])
def test_the_setting_changes_what_a_search_finds(agents, shortlist, search, turn, method, found):  # noqa: F811
    agents(WEEKEND, ("Budget", "Send the budget.", "Sent."))
    search(method, stub_embedder({**MEANING, "Budget": [-1.0, 0.0]}))

    _, [result] = turn("hi", '{"query": "Sunday"}')

    assert [agent["name"] for agent in result["result"]["agents"]][:1] == found


@pytest.mark.parametrize("mode, method, listed_by", [
    ("shortlist", "bm25", "bm25"), ("shortlist", "embedding", "embedding"), ("shortlist", "hybrid", "hybrid"),
    ("full", "embedding", None),  # the full list is not ranked
])
def test_the_trace_says_which_method_ranked_the_list_and_each_search(route, search, mode, method, listed_by):  # noqa: F811
    search(method, stub_embedder({"": [1.0]}))

    spans = route(mode, [searching("dentist")], [message("Dentist")])

    [turn] = spans["interaction.turn"]
    assert _meta(turn, "search_method") == listed_by
    if mode == "shortlist":
        assert [found["search_method"] for found in _meta(turn, "searches")] == [method]
        assert _meta(spans["search_agents"][0], "search_method") == method


@pytest.fixture()
def no_model(monkeypatch):
    """fastembed cannot be imported, as in the default install, whatever this machine has."""
    monkeypatch.setitem(sys.modules, "fastembed", None)
    monkeypatch.setattr(agent_search, "_model", None)
    monkeypatch.setattr(agent_search, "_model_error", None)
    monkeypatch.setattr(agent_search, "_warned", set())


def failing_embedder(texts):
    raise RuntimeError("model crashed")


@pytest.mark.parametrize("broken", ["missing", "failing"])
def test_without_a_working_model_the_list_and_searches_fall_back_to_bm25(
        route, search, no_model, caplog, broken):  # noqa: F811
    search("embedding", failing_embedder if broken == "failing" else None)

    route("shortlist", [searching("dentist")], [message("Dentist")])
    turns = route("shortlist", [searching("dentist")], [message("Dentist")])["interaction.turn"]

    assert [_meta(turn, "search_method") for turn in turns] == ["bm25", "bm25"]
    assert [_meta(turn, "searches") for turn in turns] == [
        [{"success": True, "agents_found": ["Dentist"], "search_method": "bm25"}]] * 2
    assert len([r for r in caplog.records if "ROUTER_SEARCH" in r.getMessage()]) == 1  # not once a turn


def test_a_model_that_cannot_load_is_not_loaded_again_every_turn(agents, shortlist, search, no_model, monkeypatch):  # noqa: F811
    tries = []

    def cannot_load(name):
        tries.append(name)
        raise OSError("no network to download the model")

    monkeypatch.setitem(sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=cannot_load))
    agents(WEEKEND, "Budget")
    search("hybrid")

    assert shown("Sunday") == shown("Sunday")  # BM25 both times
    assert len(tries) == 1


def test_the_default_ranks_by_words_and_never_touches_the_model(agents, shortlist, turn, monkeypatch):  # noqa: F811
    """The prompt is the one ADR 2 measured: these lines are BM25's, as in test_router_roster."""
    assert get_settings().router_search == "bm25"

    def no_model():
        raise AssertionError("the default must not load the model")

    monkeypatch.setattr(agent_search, "_model_embedder", no_model)
    agents(WEEKEND, ("Budget", "Send the budget.", "Sent."), *"abcdef")

    [request, _], [result] = turn("budget", '{"query": "Sunday"}')

    assert "<active_agents>\n" + "\n".join([
        '<agent name="Budget" purpose="Send the budget." status="Sent." />',  # the only match
        # then the agents used last: those with logs, then the newest without
        '<agent name="Nital weekend plans" purpose="Reply to Nital\'s weekend email saying Saturday works." '
        'status="Sent." />',
        *[f'<agent name="{name}" />' for name in "fed"],
        "3 more agents are not shown. If this request may continue earlier work and no agent listed above fits, "
        "call search_agents before creating a new agent.",
    ]) + "\n</active_agents>" in request["messages"][0]["content"]
    assert result["result"] == {"agents": []}  # BM25 finds no agent without the word


def test_ranking_by_meaning_runs_off_the_event_loop(route, search):  # noqa: F811
    """The model can take a while, and the server's other requests wait on the event loop meanwhile."""
    on_loop = []

    def embed(texts):
        try:
            asyncio.get_running_loop()
            on_loop.append(True)
        except RuntimeError:
            on_loop.append(False)
        return [[1.0]] * len(texts)

    search("embedding", embed)
    route("shortlist", [searching("dentist")], [message("Dentist")])

    assert len(on_loop) >= 2 and not any(on_loop)  # the short list, then the search


class FakeModel:
    """Stands in for fastembed's TextEmbedding, and keeps every text it is asked to embed."""

    seen: list[str] = []

    def __init__(self, name):
        pass

    def embed(self, texts):
        texts = list(texts)
        FakeModel.seen.extend(texts)
        return [types.SimpleNamespace(tolist=lambda: [1.0, 0.0]) for _ in texts]


@pytest.fixture()
def fake_model(monkeypatch, no_model):
    monkeypatch.setitem(sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=FakeModel))
    monkeypatch.setattr(FakeModel, "seen", [])
    return FakeModel.seen


def test_each_card_is_embedded_once_until_its_log_changes_and_each_message_every_time(
        agents, shortlist, search, fake_model):  # noqa: F811
    agents(WEEKEND, ("Budget", "Send the budget.", "Sent."))
    search("embedding")

    shown("Sunday is better")
    shown("Sunday is better")
    assert sorted(fake_model) == sorted([
        "Sunday is better", "Sunday is better",  # a message is never kept
        "Reply to Nital's weekend email saying Saturday works. Sent. Nital weekend plans",
        "Send the budget. Sent. Budget",
    ])

    fake_model.clear()
    get_execution_agent_logs().record_agent_response("Budget", "Paid.")
    shown("Sunday is better")
    assert sorted(fake_model) == ["Send the budget. Paid. Budget", "Sunday is better"]


def test_turns_at_the_same_time_load_the_model_once(agents, search, no_model, monkeypatch):  # noqa: F811
    """Turns rank in worker threads, so two can ask for the model before either has it."""
    loads, gate = [], threading.Event()

    class SlowModel(FakeModel):
        def __init__(self, name):
            loads.append(name)
            gate.wait(5)

    monkeypatch.setitem(sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=SlowModel))
    agents(WEEKEND, ("Budget", "Send the budget.", "Sent."))
    search("embedding")

    with ThreadPoolExecutor(4) as pool:
        found = [pool.submit(agent_search.search_cards, "Sunday") for _ in range(4)]
        deadline = time.monotonic() + 0.5  # long enough for a second load to start, if one could
        while len(loads) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        gate.set()
        methods = [future.result().search_method for future in found]

    assert loads == [agent_search.EMBEDDING_MODEL]
    assert methods == ["embedding"] * 4


def test_a_mistake_in_the_ranking_is_not_hidden_by_the_fall_back(agents, search):  # noqa: F811
    """Only the model failing falls back to BM25; a bug in the code around it must still fail the turn."""
    agents(WEEKEND, "Budget")

    def wrong_shape(texts):
        raise ValueError("vectors of different lengths")

    search("embedding", wrong_shape)

    with pytest.raises(ValueError):
        agent_search.search_cards("Sunday")


class OnnxFail(Exception):
    """Like onnxruntime's errors, which are not RuntimeErrors."""


def test_the_model_failing_to_embed_falls_back_and_warns_once_per_error(
        agents, search, fake_model, monkeypatch, caplog):  # noqa: F811
    errors = iter(["out of memory", "out of memory", "bad input", "out of memory"])

    def fails(self, texts):
        raise OnnxFail(next(errors))

    monkeypatch.setattr(FakeModel, "embed", fails)
    agents(WEEKEND, "Budget")
    search("embedding")

    methods = [agent_search.search_cards("Sunday").search_method for _ in range(4)]

    assert methods == ["bm25"] * 4
    warned = [r.getMessage() for r in caplog.records if "ROUTER_SEARCH" in r.getMessage()]
    assert len(warned) == 2 and "out of memory" in warned[0] and "bad input" in warned[1]


def test_a_model_that_could_not_load_is_tried_again_after_a_while(agents, search, fake_model, monkeypatch):  # noqa: F811
    """A download that failed for want of a network should not need a restart."""
    now, tries = [1000.0], []

    def first_fails(self, name):
        tries.append(now[0])
        if len(tries) == 1:
            raise OSError("no network to download the model")

    monkeypatch.setattr(agent_search, "_clock", lambda: now[0])
    monkeypatch.setattr(FakeModel, "__init__", first_fails)
    agents(WEEKEND, "Budget")
    search("embedding")

    methods = []
    for later in (0, agent_search.RETRY_AFTER - 1, agent_search.RETRY_AFTER, agent_search.RETRY_AFTER + 1):
        now[0] = 1000.0 + later
        methods.append(agent_search.search_cards("Sunday").search_method)

    assert methods == ["bm25", "bm25", "embedding", "embedding"]
    assert tries == [1000.0, 1000.0 + agent_search.RETRY_AFTER]


def test_a_caller_can_ask_whether_the_model_loads(fake_model, monkeypatch):
    assert agent_search.embedding_unavailable() is None

    def cannot_load(self, name):
        raise OSError("no network to download the model")

    monkeypatch.setattr(agent_search, "_model", None)
    monkeypatch.setattr(FakeModel, "__init__", cannot_load)
    assert "no network to download the model" in agent_search.embedding_unavailable()
