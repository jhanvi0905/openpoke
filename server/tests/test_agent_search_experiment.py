"""The agent_search experiment runner from command line to CSV, with the router's replies scripted."""

import argparse
import asyncio
import csv
import hashlib
import json
import os
import re
import runpy
import sys

import pytest

from server.agents.interaction_agent.agent import build_system_prompt
from server.agents.interaction_agent.tools import get_tool_schemas
from server.config import get_settings
from server.openrouter_client import client as llm_client
from server.services.execution import log_store, roster

TODAYS_REUSE_LINE = "- IMPORTANT: When using `send_message_to_agent`, always prefer to send messages to a relevant"
SAME_ITEM_LINE = (
    "- IMPORTANT: When using `send_message_to_agent`, reuse an existing agent when the request is about the same item "
    "that agent worked on (the same email thread, booking, reminder or search), even if the user now wants something "
    "different done with it. Pass the request on by using that agent's exact `agent_name`. Sharing only a person or a "
    "topic word is not enough: that is a new task and gets a new agent."
)


def tool_call(name, **arguments):
    call = {"id": f"call_{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
    return {"choices": [{"message": {"content": "", "tool_calls": [call]}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10}}


def greet_then_pick(agent):
    """A router that greets the user, then messages ``agent``."""

    def reply(payload):
        if len(payload["messages"]) == 1:
            return tool_call("send_message_to_user", message="On it.")
        return tool_call("send_message_to_agent", agent_name=agent, instructions="Go.")

    return reply


def read(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture()
def router(monkeypatch):
    """Scripts the model: set ``router.reply``; ``router.sent`` holds every request made to it."""
    environ = dict(os.environ)
    from evals import run_t5  # noqa: F401  (sets environment variables when imported)

    state = argparse.Namespace(sent=[], reply=greet_then_pick("Flight to Bangalore"))
    sleep = asyncio.sleep

    async def answer(**payload):
        state.sent.append({**payload, "messages": list(payload["messages"])})
        return state.reply(payload)

    monkeypatch.setattr(llm_client, "_post_chat_completion", answer)
    monkeypatch.setattr(asyncio, "sleep", lambda _: sleep(0))  # no waiting between attempts
    settings = get_settings()
    for name in ("variant", "repeat", "seed"):  # T5 overwrites these; put them back afterwards
        monkeypatch.setattr(settings, name, getattr(settings, name))
    monkeypatch.setattr(settings, "router_roster", "full")  # what the experiment was recorded with
    monkeypatch.setattr(roster, "_agent_roster", roster._agent_roster)
    monkeypatch.setattr(log_store, "_execution_agent_logs", log_store._execution_agent_logs)
    yield state
    os.environ.clear()
    os.environ.update(environ)


@pytest.fixture()
def run(router, monkeypatch):
    """Run the experiment as its command line would, and return the requests it sent."""

    def start(*args):
        router.sent.clear()
        monkeypatch.setattr(sys, "argv", ["run.py", *map(str, args)])
        runpy.run_module("evals.experiments.agent_search.run", run_name="__main__")
        return list(router.sent)

    return start


def test_same_item_changes_only_the_reuse_line_of_todays_request(run, router, tmp_path):
    """T5's baseline sends what the app builds, so everything but the rule must match it."""
    from evals import run_t5

    which = ("--sizes", 100, 1000, "--ids", "Q18", "N01", "--out")
    ours = run("--arm", "same-item", "--seeds", 1, *which, tmp_path / "ours.csv")
    router.sent.clear()
    asyncio.run(run_t5.main(argparse.Namespace(
        arm="baseline", sizes=[100, 1000], repeats=1, ids=["Q18", "N01"], out=tmp_path / "today.csv")))
    today = router.sent

    def without_rule(sent):
        # The cache key only names the run; the model never sees it.
        return sorted(json.dumps({k: v for k, v in request.items() if k not in ("system", "prompt_cache_key")})
                      for request in sent)

    assert len(ours) == 8  # 2 sizes, 2 queries, a greeting and a dispatch each
    assert without_rule(ours) == without_rule(today)
    assert {request["system"] for request in today} == {build_system_prompt()}
    [system] = {request["system"] for request in ours}
    [(old, new)] = [pair for pair in zip(build_system_prompt().split("\n"), system.split("\n"), strict=True)
                    if pair[0] != pair[1]]
    assert old.startswith(TODAYS_REUSE_LINE)
    assert new == SAME_ITEM_LINE


@pytest.mark.parametrize("arm, recorded", [
    ("search", "7014180f57c657ec"),
    ("rule", "5a6f1a65461be0a7"),
])
def test_recorded_options_still_send_what_produced_their_results(run, tmp_path, arm, recorded):
    """Fingerprints of the rule, list and extra tools, taken before `same-item` was added."""
    [first, _] = run("--arm", arm, "--sizes", 100, "--seeds", 1, "--ids", "Q18", "--out", tmp_path / "out.csv")

    rule = [line for line in first["system"].split("\n") if line not in build_system_prompt().split("\n")]
    shown = re.search(r"<active_agents>\n(.*?)\n</active_agents>", first["messages"][0]["content"], re.S).group(1)
    extra_tools = [tool for tool in first["tools"] if tool not in get_tool_schemas()]
    sent = json.dumps([rule, shown, extra_tools], sort_keys=True)
    assert hashlib.sha256(sent.encode()).hexdigest()[:16] == recorded


def test_rows_are_added_to_the_file_so_one_errored_request_can_run_again(run, router, tmp_path):
    out = tmp_path / "out.csv"

    def fail_one(payload):
        if "PNR" in payload["messages"][0]["content"]:
            return {"error": "overloaded"}
        return greet_then_pick("Sam contract renewal")(payload)

    router.reply = fail_one
    run("--arm", "same-item", "--sizes", 100, "--seeds", 1, 2, "--ids", "Q05", "Q18", "--out", out)
    rows = read(out)
    assert sorted((r["agents"], r["repeat"], r["id"], r["outcome"]) for r in rows) == [
        ("100", "1", "Q05", "correct"), ("100", "1", "Q18", "error"),
        ("100", "2", "Q05", "correct"), ("100", "2", "Q18", "error")]
    assert all("overloaded" in r["error"] for r in rows if r["outcome"] == "error")

    router.reply = greet_then_pick("Flight to Bangalore")
    sent = run("--arm", "same-item", "--sizes", 100, "--seeds", 2, "--ids", "Q18", "--out", out)

    assert len(sent) == 2  # only that request: a greeting and a dispatch
    after = read(out)
    assert after[:4] == rows  # nothing paid for is lost, and one row is one routed request
    [again] = after[4:]
    assert (again["agents"], again["repeat"], again["id"]) == ("100", "2", "Q18")
    assert (again["chosen"], again["outcome"], again["calls"]) == ("Flight to Bangalore", "correct", "2")


def test_a_stopped_run_keeps_the_requests_it_already_routed(run, router, monkeypatch, tmp_path):
    from evals import run_t5

    out = tmp_path / "out.csv"

    def stop_at_the_second(payload):
        if "PNR" in payload["messages"][0]["content"]:
            raise KeyboardInterrupt
        return greet_then_pick("Sam contract renewal")(payload)

    router.reply = stop_at_the_second
    monkeypatch.setattr(run_t5, "PARALLEL", 1)
    with pytest.raises(KeyboardInterrupt):
        run("--arm", "same-item", "--sizes", 100, "--seeds", 1, "--ids", "Q05", "Q18", "--out", out)

    assert [(r["id"], r["outcome"]) for r in read(out)] == [("Q05", "correct")]
