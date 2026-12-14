"""T5 from command line to CSV, with the router's replies scripted."""

import argparse
import asyncio
import json
import runpy
import sys

import pytest

from evals.roster_gen import EVALS_DIR
from server.agents.interaction_agent.runtime import InteractionAgentRuntime
from server.config import get_settings
from test_agent_search_experiment import greet_then_pick, read, router, tool_call  # noqa: F401

OWNER = "Flight to Bangalore"  # of Q18, which shares no word with the name


@pytest.fixture()
def run(router, monkeypatch):  # noqa: F811
    """Run T5 as its command line would, and return the requests it sent."""
    monkeypatch.setattr(get_settings(), "router_roster", "full")  # a flag overwrites it; put it back afterwards

    def start(*args):
        router.sent.clear()
        monkeypatch.setattr(sys, "argv", ["run_t5.py", *map(str, args)])
        runpy.run_module("evals.run_t5", run_name="__main__")
        return list(router.sent)

    return start


def script(*calls):
    """A router that makes these tool calls in order, then repeats the last one."""

    def reply(payload):
        turn = sum(message["role"] == "assistant" for message in payload["messages"])
        name, arguments = calls[min(turn, len(calls) - 1)]
        return tool_call(name, **arguments)

    return reply


GREET = ("send_message_to_user", {"message": "On it."})
PICK = ("send_message_to_agent", {"agent_name": OWNER, "instructions": "Go."})


def search(query):
    return ("search_agents", {"query": query})


def tool_results(request):
    return [message["content"] for message in request["messages"] if message["role"] == "tool"]


def test_the_router_can_search_and_then_message_the_agent_it_found(run, router, tmp_path):  # noqa: F811
    router.reply = script(GREET, search("bangalore flight booking"), PICK)

    sent = run("--arm", "new", "--roster", "shortlist", "--sizes", 100, "--seeds", 1, "--ids", "Q18",
               "--out", tmp_path / "t5.csv")

    greeting, found = tool_results(sent[-1])
    assert greeting == '{"status": "delivered"}'
    found = json.loads(found)
    assert (found["tool"], found["status"]) == ("search_agents", "success")
    assert found["arguments"] == {"query": "bangalore flight booking"}
    assert found["result"]["agents"][0] == {
        "name": OWNER, "purpose": "Find the confirmation email for the Bangalore flight and pull the booking reference.",
        "status": "Done."}
    [row] = read(tmp_path / "t5.csv")
    assert (row["outcome"], row["chosen"], row["calls"], row["agents_listed"]) == ("correct", OWNER, "3", "10")
    assert (row["roster"], row["searches"], row["owner_found"]) == ("shortlist", "bangalore flight booking", "True")


@pytest.mark.parametrize("query_id, searched, listed, found", [
    ("Q16", "catering", "False", "True"),
    ("Q16", "zebra", "False", "False"),
    ("Q05", "zebra", "True", "False"),
    ("N01", "meera", "", ""),  # no agent owns it, so there is none to list or find
])
def test_a_row_says_whether_the_owner_was_listed_and_found(run, router, tmp_path, query_id, searched, listed, found):  # noqa: F811
    router.reply = script(search(searched), search("another one"), PICK)
    run("--arm", "new", "--roster", "shortlist", "--sizes", 1000, "--seeds", 1, "--ids", query_id,
        "--out", tmp_path / "t5.csv")
    [row] = read(tmp_path / "t5.csv")
    assert (row["owner_listed"], row["searches"], row["owner_found"]) == (listed, f"{searched} || another one", found)


def test_a_search_without_a_query_is_told_what_the_app_would_say(run, router, tmp_path):  # noqa: F811
    router.reply = script(("search_agents", {}), PICK)
    sent = run("--arm", "new", "--roster", "shortlist", "--sizes", 100, "--seeds", 1, "--ids", "Q18",
               "--out", tmp_path / "t5.csv")
    [result] = map(json.loads, tool_results(sent[-1]))
    assert result["status"] == "error" and "query" in result["error"]["error"]
    [row] = read(tmp_path / "t5.csv")
    assert (row["searches"], row["owner_found"]) == ("(no query)", "False")  # not the same as never searching


@pytest.mark.parametrize("roster, allowed", [
    ("full", 3),  # as recorded in the baseline
    ("shortlist", InteractionAgentRuntime.MAX_TOOL_ITERATIONS),
])
def test_a_router_that_never_picks_is_stopped(run, router, tmp_path, roster, allowed):  # noqa: F811
    router.reply = script(GREET)
    sent = run("--arm", "new", "--roster", roster, "--sizes", 100, "--seeds", 1, "--ids", "Q18",
               "--out", tmp_path / "t5.csv")
    [row] = read(tmp_path / "t5.csv")
    assert (len(sent), row["calls"], row["outcome"]) == (allowed, str(allowed), "no_dispatch")


@pytest.mark.parametrize("agent, outcome", [(OWNER, "correct"), ("Trip south PNR lookup", "duplicate")])
def test_a_router_that_searches_twice_still_gets_to_pick(run, router, tmp_path, agent, outcome):  # noqa: F811
    pick = ("send_message_to_agent", {"agent_name": agent, "instructions": "Go."})
    router.reply = script(GREET, search("trip south"), search("flight"), GREET, pick)
    run("--arm", "new", "--roster", "shortlist", "--sizes", 100, "--seeds", 1, "--ids", "Q18",
        "--out", tmp_path / "t5.csv")
    [row] = read(tmp_path / "t5.csv")
    assert (row["calls"], row["outcome"]) == ("5", outcome)


def test_the_mode_is_the_apps_unless_a_flag_says_otherwise(run, tmp_path, monkeypatch):
    out = ("--sizes", 100, "--seeds", 1, "--ids", "Q18", "--out")

    def offers_search(sent):
        return [tool["function"]["name"] for tool in sent[0]["tools"]][-1] == "search_agents"

    assert not offers_search(run("--arm", "a", *out, tmp_path / "a.csv"))
    monkeypatch.setattr(get_settings(), "router_roster", "shortlist")
    assert offers_search(run("--arm", "b", *out, tmp_path / "b.csv"))
    assert not offers_search(run("--arm", "c", "--roster", "full", *out, tmp_path / "c.csv"))


def test_a_full_list_run_answers_a_search_as_it_always_did(run, router, tmp_path):  # noqa: F811
    router.reply = script(search("flight"), PICK)
    sent = run("--arm", "new", "--sizes", 100, "--seeds", 1, "--ids", "Q18", "--out", tmp_path / "t5.csv")
    assert tool_results(sent[-1]) == ['{"status": "delivered"}']


def test_other_queries_run_in_the_same_worlds(run, tmp_path):
    queries = tmp_path / "more.yaml"
    queries.write_text(f'queries:\n  - {{id: X1, text: "Which gate do I leave from?", owner: "{OWNER}", kind: other}}\n')

    [first, _] = run("--arm", "new", "--queries", queries, "--sizes", 100, "--seeds", 1, "--out", tmp_path / "t5.csv")

    assert "<new_user_message>\nWhich gate do I leave from?\n</new_user_message>" in first["messages"][0]["content"]
    [row] = read(tmp_path / "t5.csv")
    assert (row["queries"], row["id"], row["kind"], row["outcome"]) == ("more", "X1", "other", "correct")


def test_a_misspelt_owner_is_refused_before_any_request(run, router, tmp_path):  # noqa: F811
    queries = tmp_path / "more.yaml"
    queries.write_text('queries:\n  - {id: X1, text: "Which gate?", owner: "Flights to Bangalore", kind: other}\n')
    with pytest.raises(SystemExit, match="X1"):
        run("--arm", "new", "--queries", queries, "--sizes", 100, "--seeds", 1, "--out", tmp_path / "t5.csv")
    assert not router.sent


def test_one_errored_request_can_run_again_without_losing_any_row(run, router, tmp_path, capsys):  # noqa: F811
    out = tmp_path / "t5.csv"

    def fail_one(payload):
        if "PNR" in payload["messages"][0]["content"]:
            return {"error": "overloaded"}
        return greet_then_pick("Sam contract renewal")(payload)

    router.reply = fail_one
    run("--arm", "new", "--sizes", 100, "--repeats", 2, "--ids", "Q05", "Q18", "--out", out)
    rows = read(out)
    assert sorted((r["repeat"], r["id"], r["outcome"]) for r in rows) == [
        ("1", "Q05", "correct"), ("1", "Q18", "error"), ("2", "Q05", "correct"), ("2", "Q18", "error")]
    assert "scored 2/4" in capsys.readouterr().out

    router.reply = greet_then_pick(OWNER)
    sent = run("--arm", "new", "--sizes", 100, "--seeds", 2, "--ids", "Q18", "--out", out)

    assert len(sent) == 2  # only that request: a greeting and a dispatch
    after = read(out)
    assert after[:4] == rows
    assert [(r["repeat"], r["id"], r["outcome"]) for r in after[4:]] == [("2", "Q18", "correct")]
    assert "scored 3/4" in capsys.readouterr().out  # the summary covers the whole file


def test_a_second_answer_cannot_replace_the_first_in_the_summary(run, router, tmp_path, capsys):  # noqa: F811
    again = ("--arm", "new", "--sizes", 100, "--seeds", 1, "--ids", "Q18", "--out", tmp_path / "t5.csv")
    router.reply = greet_then_pick("A new agent")
    run(*again)
    router.reply = greet_then_pick(OWNER)
    capsys.readouterr()
    run(*again)
    assert "accuracy   0%  duplicates 100%  scored 1/1" in capsys.readouterr().out


def test_a_stopped_run_keeps_the_requests_it_already_routed(router, monkeypatch, tmp_path):  # noqa: F811
    from evals import run_t5

    def stop_at_the_second(payload):
        if "PNR" in payload["messages"][0]["content"]:
            raise KeyboardInterrupt
        return greet_then_pick("Sam contract renewal")(payload)

    router.reply = stop_at_the_second
    monkeypatch.setattr(run_t5, "PARALLEL", 1)
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(run_t5.main(argparse.Namespace(
            arm="new", sizes=[100], repeats=1, ids=["Q05", "Q18"], out=tmp_path / "t5.csv")))

    assert [(r["id"], r["outcome"]) for r in read(tmp_path / "t5.csv")] == [("Q05", "correct")]


def test_a_file_with_other_columns_is_refused_before_any_request(run, router, tmp_path):  # noqa: F811
    """Such as the recorded baseline, which is where `--arm baseline` writes by default."""
    recorded = (EVALS_DIR / "results" / "t5_baseline.csv").read_bytes()
    out = tmp_path / "t5_baseline.csv"
    out.write_bytes(recorded)
    with pytest.raises(SystemExit, match="other columns"):
        run("--arm", "baseline", "--sizes", 100, "--seeds", 1, "--ids", "Q18", "--out", out)
    assert out.read_bytes() == recorded
    assert router.sent == []
