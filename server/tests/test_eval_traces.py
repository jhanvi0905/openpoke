"""What a run sends to Langfuse, so the dashboard can split and filter it, and a wrong route explains itself."""

import json

import pytest

from server import observability
from server.services.execution import agent_search
from server.services.execution import get_execution_agent_logs
from test_eval_run import GREET, OWNER, pick, read, router, run, script, search  # noqa: F401
from test_tracing import _by_name, _meta, exporter  # noqa: F401  (in-memory Langfuse client)

TAGS = "langfuse.trace.tags"
UNLISTED = "Alex Chen catering"  # owner of Q16, which the short list misses at 1,000 agents


@pytest.fixture()
def traced(exporter, run, router, tmp_path):  # noqa: F811
    """Returns a function that routes one query with a scripted router; gives its routing span, all spans and scores."""

    def start(name, *calls, query="Q18", size=100):
        router.reply = script(*calls)
        run(name, "--sizes", size, "--repeats", 1, "--ids", query, "--max-requests", 1, "--out", tmp_path / "out.csv")
        exporter[1].flush()
        spans = exporter[0].get_finished_spans()
        [routing] = _by_name(spans)["t5.routing"]
        return routing, spans, exporter[1].scores

    return start


@pytest.mark.parametrize("name, roster, listed", [
    ("baseline", "full", 100), ("short_list", "shortlist", 10), ("bm25_search", "full", 5)])
def test_a_request_is_one_trace_that_says_what_ran_and_what_was_listed(traced, name, roster, listed):
    routing, spans, _ = traced(name, GREET, pick(OWNER))

    assert len({span.context.trace_id for span in spans}) == 1
    assert sum(span.name == "llm.interaction" for span in spans) == 2
    for span in spans:
        assert span.attributes["langfuse.trace.name"] == "t5-routing"
        assert {"t5", f"arm:{name}", f"roster:{roster}", "world:100", "kind:paraphrase", "repeat:1"} <= set(
            span.attributes[TAGS])
    assert (_meta(routing, "router_roster"), _meta(routing, "roster_size")) == (roster, 100)
    assert len(_meta(routing, "roster_names_shown")) == listed
    assert _meta(routing, "roster_tokens_est") > 0
    assert (_meta(routing, "search_count"), _meta(routing, "searches")) == (0, [])


@pytest.mark.parametrize("query, agent, scores", [
    ("Q18", OWNER, {"routing_correct": 1, "duplicate_agent": 0, "right_agent_seen": "In the list"}),
    ("Q18", "Trip south PNR lookup", {"routing_correct": 0, "duplicate_agent": 1, "right_agent_seen": "In the list"}),
    ("Q18", "Meera invoice 4821", {"routing_correct": 0, "duplicate_agent": 0, "right_agent_seen": "In the list"}),
    ("N01", "Meera Q2 pricing summary", {"routing_correct": 1, "duplicate_agent": 0, "new_task_to_old_agent": 0}),
    ("N01", "Meera invoice 4821", {"routing_correct": 0, "duplicate_agent": 0, "new_task_to_old_agent": 1}),
])
def test_each_trace_has_the_scores_the_dashboard_charts(traced, query, agent, scores):
    _, spans, sent = traced("baseline", GREET, pick(agent), query=query)

    assert {score["name"]: score["value"] for score in sent} == {
        **scores, "active_agents_count": 100, "first_prompt_tokens": 100}
    assert {score["trace_id"] for score in sent} == {format(spans[0].context.trace_id, "032x")}
    assert {score["name"] for score in sent if score["data_type"] != "NUMERIC"} <= {"right_agent_seen"}


@pytest.mark.parametrize("searched, seen", [("catering", "Found by search"), ("zebra", "Missed")])
def test_a_trace_says_how_the_right_agent_could_be_seen(traced, searched, seen):
    _, _, scores = traced("short_list", search(searched), pick(UNLISTED), query="Q16", size=1000)
    assert [score["value"] for score in scores if score["name"] == "right_agent_seen"] == [seen]


def test_a_failure_shows_the_query_its_owner_and_the_choice(traced):
    routing, _, _ = traced("baseline", GREET, pick("Trip south PNR lookup"))

    assert "What's the PNR for my trip south next week?" in routing.attributes["langfuse.observation.input"]
    assert json.loads(routing.attributes["langfuse.observation.output"]) == {
        "should_pick": OWNER, "picked": "Trip south PNR lookup", "outcome": "duplicate"}


@pytest.mark.parametrize("name, calls, decision, seen", [
    ("baseline", [GREET, pick("flight to bangalore!")], "reuse", "listed"),
    ("baseline", [GREET, pick("Trip south PNR lookup")], "create", "new_agent"),
    ("short_list", [search("catering"), pick(UNLISTED.upper())], "reuse", "found_by_search"),
    ("bm25_search", [search("catering"), pick(UNLISTED)], "reuse", "found_by_search"),
    ("short_list", [GREET, pick(UNLISTED)], "reuse", "never_shown"),
    ("short_list", [search("flight"), pick("Trip south PNR lookup")], "create", "new_agent"),
])
def test_a_trace_says_whether_the_chosen_agent_had_been_shown(traced, name, calls, decision, seen):
    routing, _, _ = traced(name, *calls, query="Q16", size=1000)
    [dispatch] = _meta(routing, "dispatches")
    assert dispatch == {"requested_name": calls[-1][1]["agent_name"], "decision": decision, "chosen_agent_seen": seen}
    # As on the app's route.send_message_to_agent span, so one filter covers both.
    assert (_meta(routing, "decision"), _meta(routing, "chosen_agent_seen")) == (decision, seen)


def test_searches_are_sent_with_their_synthetic_queries(traced):
    routing, _, _ = traced("short_list", search("bangalore flight booking"), search("zebra"), pick(OWNER))
    first, second = _meta(routing, "searches")
    assert _meta(routing, "search_count") == 2
    assert (first["query"], first["success"], first["agents_found"][0]) == ("bangalore flight booking", True, OWNER)
    assert second == {"query": "zebra", "success": True, "agents_found": [], "search_method": "bm25"}


def test_no_dispatch_leaves_the_choice_empty(traced):
    routing, _, _ = traced("short_list", GREET)
    assert _meta(routing, "dispatches") == []
    assert _meta(routing, "decision") is None


@pytest.mark.parametrize("name", ["baseline", "short_list"])
def test_broken_tracing_never_loses_a_paid_answer(traced, exporter, tmp_path, monkeypatch, name):  # noqa: F811
    def broken(*_, **__):
        raise RuntimeError("tracing is broken")

    monkeypatch.setattr(exporter[1], "create_score", broken)
    monkeypatch.setattr("server.agents.interaction_agent.tools.chosen_agent_seen", broken)
    traced(name, GREET, pick(OWNER))

    [row] = read(tmp_path / "out.csv")
    assert (row["outcome"], row["error"]) == ("correct", "")


def test_results_are_unaffected_when_langfuse_cannot_start(run, tmp_path):  # noqa: F811
    observability.set_langfuse_client(observability._NoopLangfuse())
    run("baseline", "--sizes", 100, "--repeats", 1, "--ids", "Q18", "--max-requests", 1, "--out", tmp_path / "out.csv")
    [row] = read(tmp_path / "out.csv")
    assert (row["outcome"], row["error"]) == ("correct", "")


def test_a_practice_run_is_not_traced(exporter, run):  # noqa: F811
    run("baseline", "--practice")
    exporter[1].flush()
    assert exporter[0].get_finished_spans() == () and not exporter[1].scores


def test_the_router_prompt_can_use_what_each_agent_has_done(run, tmp_path):  # noqa: F811
    """A prompt that shows agents' tasks must find them, or it would be scored on blanks."""
    run("baseline", "--sizes", 100, "--repeats", 1, "--ids", "Q18", "--max-requests", 1, "--out", tmp_path / "out.csv")
    assert "Bangalore flight" in get_execution_agent_logs().load_transcript(OWNER)


@pytest.mark.parametrize("name, method", [("short_list", "bm25"), ("embedding_search", "embedding")])
def test_a_trace_says_which_method_ranked_the_list_and_each_search(traced, monkeypatch, name, method):
    monkeypatch.setattr(agent_search, "_model_embedder", lambda: lambda texts: [[1.0]] * len(texts))
    routing, _, _ = traced(name, search("catering"), pick(UNLISTED), query="Q16")
    assert _meta(routing, "search_method") == method
    assert [found["search_method"] for found in _meta(routing, "searches")] == [method]


def test_a_paid_run_by_meaning_refuses_to_start_without_the_model(run, router, tmp_path, monkeypatch):
    """Else it would pay for a BM25 run and call it embeddings."""
    def cannot_load():
        raise ImportError("No module named 'fastembed'")

    monkeypatch.setattr(agent_search, "_model_embedder", cannot_load)
    with pytest.raises(SystemExit, match="requirements-search.txt"):
        run("embedding_search", "--sizes", 100, "--repeats", 1, "--ids", "Q18", "--max-requests", 1,
            "--out", tmp_path / "out.csv")
    assert router.sent == []


def test_each_row_links_to_its_trace(traced, exporter, tmp_path):  # noqa: F811
    exporter[1]._project_id = "project-1"  # the SDK asks the API for it once; there is no API here
    routing, _, _ = traced("baseline", GREET, pick(OWNER))

    [row] = read(tmp_path / "out.csv")
    assert row["trace_url"] == f"http://127.0.0.1:9/project/project-1/traces/{routing.context.trace_id:032x}"


def test_a_row_without_a_trace_has_no_link(run, router, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(observability, "_client", observability._NoopLangfuse())  # Langfuse could not start
    run("baseline", "--sizes", 100, "--repeats", 1, "--ids", "Q18", "--max-requests", 1, "--out", tmp_path / "out.csv")
    [row] = read(tmp_path / "out.csv")
    assert row["trace_url"] == ""


def test_each_trace_names_its_run_and_config(traced, tmp_path):
    routing, _, _ = traced("baseline", GREET, pick(OWNER))

    [row] = read(tmp_path / "out.csv")
    assert {f"run:{row['run_id']}", f"config:{row['config_version']}"} <= set(routing.attributes[TAGS])
