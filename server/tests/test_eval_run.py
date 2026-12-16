"""The eval runner from command line to CSV, with the router's replies scripted."""

import argparse
import asyncio
import csv
import hashlib
import json
import os
import re
import runpy
import subprocess
import sys
from datetime import datetime, timedelta, timezone
import itertools

import pytest

from evals import manifest

from evals.roster_gen import EVALS_DIR
from server import observability
from server.agents.interaction_agent.agent import build_system_prompt
from server.agents.interaction_agent.runtime import InteractionAgentRuntime
from server.agents.interaction_agent.tools import TOOL_SCHEMAS
from server.config import get_settings
from server.openrouter_client import client as llm_client
from server.services.execution import log_store, roster

OWNER = "Flight to Bangalore"  # of Q18, which shares no word with the name
EXPERIMENTS = ["baseline", "bm25_search", "same_item", "short_list", "stricter_rule"]
GREET = ("send_message_to_user", {"message": "On it."})
ONE = ("--sizes", 100, "--repeats", 1, "--ids", "Q18", "--max-requests", 1)


def pick(agent):
    return "send_message_to_agent", {"agent_name": agent, "instructions": "Go."}


def search(query):
    return "search_agents", {"query": query}


def script(*calls):
    """A router that makes these tool calls in order, then repeats the last one."""

    def reply(payload):
        turn = sum(message["role"] == "assistant" for message in payload["messages"])
        name, arguments = calls[min(turn, len(calls) - 1)]
        call = {"id": f"call_{name}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)}}
        return {"choices": [{"message": {"content": "", "tool_calls": [call]}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10}}

    return reply


def read(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def listed_in(request):
    return re.search(r"<active_agents>\n(.*?)\n</active_agents>", request["messages"][0]["content"], re.S).group(1)


def tool_results(request):
    return [message["content"] for message in request["messages"] if message["role"] == "tool"]


@pytest.fixture()
def router(monkeypatch, tmp_path_factory):
    """Scripts the model: set ``router.reply``; ``router.sent`` holds every request made to it."""
    environ = dict(os.environ)
    state = argparse.Namespace(sent=[], reply=script(GREET, pick(OWNER)))
    sleep = asyncio.sleep

    async def answer(**payload):
        state.sent.append({**payload, "messages": list(payload["messages"])})
        return state.reply(payload)

    monkeypatch.setattr(llm_client, "_post_chat_completion", answer)
    monkeypatch.setattr(asyncio, "sleep", lambda _: sleep(0))  # no waiting between attempts
    settings = get_settings()
    for name in ("variant", "repeat", "seed", "router_roster", "router_search"):  # the runner overwrites these; put them back afterwards
        monkeypatch.setattr(settings, name, getattr(settings, name))
    monkeypatch.setattr(roster, "_agent_roster", roster._agent_roster)
    monkeypatch.setattr(log_store, "_execution_agent_logs", log_store._execution_agent_logs)
    # A paid run needs Langfuse keys. These are dummies, and the client sends nothing: an in-memory one, if a
    # test set it up, or else one that does nothing.
    monkeypatch.setattr(observability, "_client", observability._client or observability._NoopLangfuse())
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-dummy")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-dummy")
    monkeypatch.setattr(observability, "uncommitted_files", lambda: [])  # a paid run refuses uncommitted code
    # Manifests go to a folder of this test's own, and each run starts a second after the last, so none collide.
    monkeypatch.setattr(manifest, "MANIFESTS_DIR", tmp_path_factory.mktemp("manifests"))
    ticks = itertools.count()
    monkeypatch.setattr(manifest, "utc_now", lambda: datetime(2026, 12, 16, 9, 0, tzinfo=timezone.utc)
                        + timedelta(seconds=next(ticks)))
    yield state
    os.environ.clear()
    os.environ.update(environ)


@pytest.fixture()
def run(router, monkeypatch):
    """Run an experiment as the command line would, and return the requests it sent."""

    def start(*args):
        router.sent.clear()
        monkeypatch.setattr(sys, "argv", ["run.py", *map(str, args)])
        runpy.run_module("evals.run", run_name="__main__")
        return list(router.sent)

    return start


def test_the_baseline_sends_what_the_app_sends(run, tmp_path):
    get_settings().router_roster = "shortlist"  # such as from .env: the baseline is still the full list
    [first, _] = run("baseline", *ONE, "--out", tmp_path / "a.csv")

    assert (first["system"], first["tools"]) == (build_system_prompt(), TOOL_SCHEMAS)
    assert listed_in(first).count("<agent ") == 100


@pytest.mark.parametrize("name, rule", [
    ("same_item", "reuse an existing agent when the request is about the same item that agent worked on"),
    ("stricter_rule", "Reuse an agent only when the request continues the exact task on its card"),
])
def test_a_rule_experiment_changes_only_the_reuse_line(run, tmp_path, name, rule):
    ours = run(name, *ONE, "--out", tmp_path / "ours.csv")
    today = run("baseline", *ONE, "--out", tmp_path / "today.csv")

    def without_rule(sent):  # the cache key only names the run; the model never sees it
        return [{k: v for k, v in request.items() if k not in ("system", "prompt_cache_key")} for request in sent]

    assert without_rule(ours) == without_rule(today)
    [(old, new)] = [pair for pair in zip(today[0]["system"].split("\n"), ours[0]["system"].split("\n"), strict=True)
                    if pair[0] != pair[1]]
    assert "always prefer to send messages to a relevant existing agent" in old
    assert rule in new


@pytest.mark.parametrize("name, recorded", [
    ("baseline", "4496e212a12feae9"),
    ("short_list", "b3f8d71334ab16a6"),
    ("bm25_search", "7b2312d361ac16b8"),
    ("stricter_rule", "7fe458d4a6137d85"),
    ("same_item", "8a1f8aece2b36ba6"),
])
def test_every_experiment_sends_exactly_what_the_runner_that_made_its_results_sent(run, router, tmp_path, name, recorded):
    """Every request of a short scripted run, fingerprinted with the earlier runners (commit 5a7a270).

    Change the runner for every experiment only if this still passes. Only what the model sees is
    fingerprinted: not the cache key, which names the run, nor the address and key of the provider.
    """
    owners = {"Q16": "Alex Chen catering", "Q18": OWNER, "N01": "Meera Q2 pricing summary"}
    searches = [search("catering flight meera")] if name in ("short_list", "bm25_search") else []

    def reply(payload):
        text = payload["messages"][0]["content"]
        query = "Q16" if "gluten" in text else "Q18" if "PNR" in text else "N01"
        return script(GREET, *searches, pick(owners[query]))(payload)

    router.reply = reply
    sent = run(name, "--repeats", 1, "--ids", *owners, "--max-requests", 6, "--out", tmp_path / "out.csv")

    seen = ("model", "system", "messages", "tools", "temperature")
    hashes = sorted(hashlib.sha256(json.dumps({key: request[key] for key in seen}, sort_keys=True).encode()).hexdigest()
                    for request in sent)
    assert len(hashes) == 6 * (2 + len(searches))  # 2 sizes and 3 requests, each greeting, searching and picking
    assert hashlib.sha256("".join(hashes).encode()).hexdigest()[:16] == recorded


@pytest.mark.parametrize("name, recorded", [
    ("bm25_search", "7014180f57c657ec"),
    ("stricter_rule", "5a6f1a65461be0a7"),
])
def test_experiments_still_send_what_produced_their_results(run, tmp_path, name, recorded):
    """Fingerprints of the rule, list and extra tools, taken from the runner that made the saved results."""
    [first, _] = run(name, *ONE, "--out", tmp_path / "out.csv")

    rule = [line for line in first["system"].split("\n") if line not in build_system_prompt().split("\n")]
    extra_tools = [tool for tool in first["tools"] if tool not in TOOL_SCHEMAS]
    sent = json.dumps([rule, listed_in(first), extra_tools], sort_keys=True)
    assert hashlib.sha256(sent.encode()).hexdigest()[:16] == recorded


def test_the_short_list_searches_with_the_apps_own_tool(run, router, tmp_path):
    router.reply = script(GREET, search("bangalore flight booking"), pick(OWNER))

    sent = run("short_list", *ONE, "--out", tmp_path / "out.csv")

    greeting, found = tool_results(sent[-1])
    assert greeting == '{"status": "delivered"}'
    found = json.loads(found)
    assert (found["tool"], found["status"]) == ("search_agents", "success")
    assert found["result"]["agents"][0] == {
        "name": OWNER, "purpose": "Find the confirmation email for the Bangalore flight and pull the booking reference.",
        "status": "Done."}
    [row] = read(tmp_path / "out.csv")
    assert (row["experiment"], row["outcome"], row["chosen"]) == ("short_list", "correct", OWNER)
    assert (row["calls"], row["agents_listed"]) == ("3", "10")
    assert (row["searches"], row["owner_found"], row["chosen_was_seen"]) == ("bangalore flight booking", "True", "True")
    assert (row["first_prompt_tokens"], row["input_tokens"], row["output_tokens"]) == ("100", "300", "30")


def test_bm25_search_answers_with_its_own_tool(run, router, tmp_path):
    router.reply = script(search("zebra"), search("bangalore flight booking"), pick(OWNER))

    sent = run("bm25_search", *ONE, "--out", tmp_path / "out.csv")

    nothing, found = tool_results(sent[-1])
    assert nothing == "No matching agents."
    assert found.startswith(f'<agent name="{OWNER}" purpose="Find the confirmation email')
    [row] = read(tmp_path / "out.csv")
    assert (row["searches"], row["owner_listed"], row["owner_found"], row["agents_listed"]) == (
        "zebra || bangalore flight booking", "False", "True", "5")


@pytest.mark.parametrize("query_id, searched, listed, found", [
    ("Q16", "catering", "False", "True"),
    ("Q16", "zebra", "False", "False"),
    ("Q05", "zebra", "True", "False"),
    ("N01", "meera", "", ""),  # no agent owns it, so there is none to list or find
])
def test_a_row_says_whether_the_owner_was_listed_and_found(run, router, tmp_path, query_id, searched, listed, found):
    router.reply = script(search(searched), search("another one"), pick(OWNER))
    run("short_list", "--sizes", 1000, "--repeats", 1, "--ids", query_id, "--max-requests", 1, "--out", tmp_path / "out.csv")
    [row] = read(tmp_path / "out.csv")
    assert (row["owner_listed"], row["searches"], row["owner_found"]) == (listed, f"{searched} || another one", found)


@pytest.mark.parametrize("name", ["short_list", "bm25_search"])
def test_a_search_without_a_query_is_not_the_same_as_never_searching(run, router, tmp_path, name):
    router.reply = script(("search_agents", {}), pick(OWNER))
    run(name, *ONE, "--out", tmp_path / "out.csv")
    [row] = read(tmp_path / "out.csv")
    assert (row["searches"], row["owner_found"], row["error"]) == ("(no query)", "False", "")


@pytest.mark.parametrize("name", ["baseline", "stricter_rule", "same_item"])
def test_a_search_that_was_not_offered_finds_nothing(run, router, tmp_path, name):
    """As in the app. The earlier experiment runner searched anyway, but no saved run asked it to."""
    router.reply = script(search("flight"), pick(OWNER))
    sent = run(name, *ONE, "--out", tmp_path / "out.csv")
    assert tool_results(sent[-1]) == ['{"status": "delivered"}']
    [row] = read(tmp_path / "out.csv")
    assert row["searches"] == ""


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_every_experiment_has_the_apps_call_limit(run, router, tmp_path, name):
    router.reply = script(GREET)
    sent = run(name, *ONE, "--out", tmp_path / "out.csv")
    [row] = read(tmp_path / "out.csv")
    limit = InteractionAgentRuntime.MAX_TOOL_ITERATIONS
    assert (len(sent), row["calls"], row["outcome"]) == (limit, str(limit), "no_dispatch")


def test_one_experiment_leaves_nothing_behind_for_the_next(run, tmp_path):
    before = run("baseline", *ONE, "--out", tmp_path / "a.csv")
    run("short_list", *ONE, "--out", tmp_path / "b.csv")
    run("bm25_search", *ONE, "--out", tmp_path / "c.csv")
    assert run("baseline", *ONE, "--out", tmp_path / "d.csv") == before


def test_each_row_records_the_app_version(run, tmp_path, monkeypatch):
    monkeypatch.setattr(observability, "resolve_release", lambda: "abc1234")
    for name in ("baseline", "bm25_search"):
        run(name, *ONE, "--out", tmp_path / f"{name}.csv")
    [baseline], [search_row] = read(tmp_path / "baseline.csv"), read(tmp_path / "bm25_search.csv")
    assert baseline["app_commit"] == "abc1234"
    # Of the app, not of the experiment, so a difference always means that the app changed.
    assert re.fullmatch(r"[0-9a-f]{8}", baseline["app_prompt"])
    assert search_row["app_prompt"] == baseline["app_prompt"]

    monkeypatch.setattr("server.agents.interaction_agent.agent.SYSTEM_PROMPT", build_system_prompt() + "\nBe brief.")
    run("baseline", *ONE, "--out", tmp_path / "edited.csv")
    [edited] = read(tmp_path / "edited.csv")
    assert edited["app_prompt"] != baseline["app_prompt"]


def test_a_paid_run_needs_a_limit_and_says_how_many_requests_it_plans(run, router, tmp_path):
    with pytest.raises(SystemExit, match="144 requests.*--max-requests"):
        run("baseline", "--out", tmp_path / "out.csv")
    with pytest.raises(SystemExit, match="144 requests.*--max-requests"):
        run("baseline", "--max-requests", 143, "--out", tmp_path / "out.csv")
    assert not router.sent


def test_requests_already_in_the_file_count_towards_the_limit(run, router, tmp_path):
    out = tmp_path / "out.csv"
    run("baseline", *ONE, "--out", out)
    with pytest.raises(SystemExit, match="1 already"):
        run("baseline", *ONE, "--out", out)
    assert not router.sent
    assert len(run("baseline", *ONE[:-1], 2, "--out", out)) == 2  # a greeting and a dispatch


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_a_practice_run_costs_nothing_and_saves_nothing(run, router, name, capsys):
    results = sorted((path, path.read_bytes()) for path in (EVALS_DIR / "results").glob("*.csv"))
    assert run(name, "--practice") == []
    assert "existing tasks right 60/60" in " ".join(capsys.readouterr().out.split())
    assert sorted((path, path.read_bytes()) for path in (EVALS_DIR / "results").glob("*.csv")) == results


def test_a_practice_run_accepts_the_unseen_requests(run, router, capsys):
    assert run("baseline", "--practice", "--queries", EVALS_DIR / "requests" / "unseen_requests.yaml") == []
    assert "existing tasks right 60/60" in " ".join(capsys.readouterr().out.split())


def test_a_practice_run_refuses_a_results_file(run, router, tmp_path):
    with pytest.raises(SystemExit, match="--out"):
        run("baseline", "--practice", "--out", tmp_path / "out.csv")
    assert not (tmp_path / "out.csv").exists()


def test_a_paid_run_needs_langfuse_set_up(run, router, tmp_path, monkeypatch):
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")
    with pytest.raises(SystemExit, match="Langfuse"):
        run("baseline", *ONE, "--out", tmp_path / "out.csv")
    assert router.sent == []
    assert run("baseline", "--practice") == []  # practice is never traced, so it needs no Langfuse


def test_a_paid_run_refuses_code_that_is_not_committed(run, router, tmp_path, monkeypatch):
    """Each row records the commit it tested, so that commit must hold all the code that ran."""
    out = tmp_path / "out.csv"
    changed = [observability._REPO_ROOT / "evals" / "run.py", observability._REPO_ROOT / "evals" / "experiments" / "idea.py"]
    monkeypatch.setattr(observability, "uncommitted_files", lambda: changed)
    with pytest.raises(SystemExit, match=r"evals/run\.py, evals/experiments/idea\.py\. Commit them first"):
        run("baseline", *ONE, "--out", out)
    assert router.sent == [] and not out.exists()
    assert run("baseline", "--practice") == []  # a practice run saves nothing, so it may test uncommitted code


def test_a_paid_run_may_follow_one_whose_results_and_manifest_are_not_committed_yet(run, router, tmp_path, monkeypatch):
    out = tmp_path / "out.csv"
    earlier = manifest.MANIFESTS_DIR / "baseline-20261216T080000-abc1234.json"
    monkeypatch.setattr(observability, "uncommitted_files", lambda: [out.resolve(), earlier])
    run("baseline", *ONE, "--out", out)
    assert len(read(out)) == 1


def test_uncommitted_files_are_changed_tracked_files_and_untracked_files_git_does_not_ignore(tmp_path, monkeypatch):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=tmp_path, check=True,
                       capture_output=True)

    git("init", "-q")
    (tmp_path / ".gitignore").write_text("ignored.txt\n")
    (tmp_path / "kept.py").write_text("a = 1\n")
    (tmp_path / "edited.py").write_text("a = 1\n")
    git("add", ".")
    git("commit", "-qm", "start")
    (tmp_path / "edited.py").write_text("a = 2\n")
    (tmp_path / "ignored.txt").write_text("x")
    (tmp_path / "new dir").mkdir()
    (tmp_path / "new dir" / "new file.py").write_text("")
    monkeypatch.setattr(observability, "_REPO_ROOT", tmp_path)

    assert sorted(observability.uncommitted_files()) == [tmp_path / "edited.py", tmp_path / "new dir" / "new file.py"]
    git("add", "-A")
    git("commit", "-qm", "all")
    assert observability.uncommitted_files() == []


def manifests():
    return sorted(manifest.MANIFESTS_DIR.glob("*.json"))


def test_a_paid_run_writes_its_manifest_before_its_first_request(run, router, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(observability, "resolve_release", lambda: "abc1234")
    seen = []

    def reply(payload):
        seen.append([path.name for path in manifests()])
        return script(GREET, pick(OWNER))(payload)

    router.reply = reply
    run("stricter_rule", *ONE, "--out", tmp_path / "out.csv")

    run_id = "stricter_rule-20261216T090000-abc1234"
    assert seen[0] == [f"{run_id}.json"]
    assert f"evals/manifests/{run_id}.json" in capsys.readouterr().out.replace(str(manifest.MANIFESTS_DIR), "evals/manifests")
    saved = json.loads((manifest.MANIFESTS_DIR / f"{run_id}.json").read_text())
    assert saved["run"] == {"run_id": run_id, "experiment": "stricter_rule", "started_at": "2026-12-16T09:00:00+00:00",
                            "requests_planned": 1}
    assert saved["code"] == {"commit": "abc1234"}
    config = saved["config"]
    assert config["model"] == "muse-spark-1.3"
    assert config["system_prompt"] == router.sent[0]["system"]  # the prompt as sent, with the rule in it
    assert config["tools"] == router.sent[0]["tools"]
    assert config["settings"] == {"router_roster": "full", "router_search": "bm25", "max_calls": 8, "parallel": 4,
                                  "attempts": 4, "temperature": 0}
    assert saved["retrieval"] == {"search_method": "not used", "embedding_model": "not used", "fastembed": "not used",
                                  "card_text": "not used"}
    assert saved["data"]["queries"]["path"] == "evals/requests/routing_queries.yaml"
    assert re.fullmatch(r"[0-9a-f]{64}", saved["data"]["queries"]["sha256"])
    assert saved["data"]["gates"]["targets"]["existing_right_min"] == 58
    assert (saved["data"]["sizes"], saved["data"]["repeats"]) == ([100], [1])
    assert set(saved["environment"]) == {"python", "langfuse", "fastembed", "httpx"}
    assert re.fullmatch(r"[0-9a-f]{12}", saved["config_version"])
    done = json.loads((manifest.MANIFESTS_DIR / f"{run_id}.done.json").read_text())
    assert done == {"run_id": run_id, "finished_at": "2026-12-16T09:00:01+00:00"}

    [row] = read(tmp_path / "out.csv")
    assert (row["run_id"], row["config_version"]) == (run_id, saved["config_version"])


def test_the_config_version_changes_with_what_the_router_is_sent_and_only_with_that(run, router, tmp_path):
    for number, name in enumerate(("baseline", "baseline", "stricter_rule", "short_list")):
        run(name, *ONE, "--out", tmp_path / f"{number}.csv")
    versions = [json.loads(path.read_text())["config_version"] for path in manifests() if "done" not in path.name]
    baseline_1, baseline_2, short_list, stricter_rule = versions  # sorted by name
    assert baseline_1 == baseline_2
    assert len({baseline_1, short_list, stricter_rule}) == 3
    short = json.loads([path for path in manifests() if path.name.startswith("short_list-") and "done" not in path.name][0]
                       .read_text())
    assert short["retrieval"]["search_method"] == "bm25" and re.fullmatch(r"[0-9a-f]{12}", short["retrieval"]["card_text"])


def test_a_manifest_is_never_overwritten(run, router, tmp_path, monkeypatch):
    monkeypatch.setattr(manifest, "utc_now", lambda: datetime(2026, 12, 16, 9, 0, tzinfo=timezone.utc))
    run("baseline", *ONE, "--out", tmp_path / "a.csv")
    first = [path.read_bytes() for path in manifests()]
    router.sent.clear()
    with pytest.raises(SystemExit, match="already exists"):
        run("baseline", *ONE, "--out", tmp_path / "b.csv")
    assert router.sent == []
    assert [path.read_bytes() for path in manifests()] == first


def test_a_practice_run_prints_its_config_version_and_writes_no_manifest(run, router, capsys):
    run("baseline", "--practice")
    out = capsys.readouterr().out
    [version] = re.findall(r"config_version ([0-9a-f]{12})", out)
    assert f"baseline runs: practice (config {version})" in out
    assert manifests() == []


def test_the_requests_come_from_gates_yaml(run, tmp_path):
    from evals.roster_gen import GATES

    run("baseline", *ONE, "--out", tmp_path / "out.csv")
    [row] = read(tmp_path / "out.csv")
    assert f"evals/requests/{row['queries']}.yaml" == GATES["queries"]


def test_other_queries_run_in_the_same_worlds(run, tmp_path):
    queries = tmp_path / "more.yaml"
    queries.write_text(f'queries:\n  - {{id: X1, text: "Which gate do I leave from?", owner: "{OWNER}", kind: other}}\n')

    [first, _] = run("baseline", "--queries", queries, "--sizes", 100, "--repeats", 1, "--max-requests", 1,
                     "--out", tmp_path / "out.csv")

    assert "<new_user_message>\nWhich gate do I leave from?\n</new_user_message>" in first["messages"][0]["content"]
    [row] = read(tmp_path / "out.csv")
    assert (row["queries"], row["id"], row["kind"], row["outcome"]) == ("more", "X1", "other", "correct")


def test_mistakes_are_refused_before_any_request(run, router, tmp_path):
    queries = tmp_path / "more.yaml"
    queries.write_text('queries:\n  - {id: X1, text: "Which gate?", owner: "Flights to Bangalore", kind: other}\n')
    out = ("--out", tmp_path / "out.csv")
    with pytest.raises(SystemExit, match="X1"):
        run("baseline", "--queries", queries, "--max-requests", 99, *out)
    with pytest.raises(SystemExit, match="Q99"):
        run("baseline", "--ids", "Q18", "Q99", "--max-requests", 99, *out)
    with pytest.raises(SystemExit):
        run("bm25-search", *ONE, *out)
    (tmp_path / "old.csv").write_text("arm,model\nbaseline,x\n")
    with pytest.raises(SystemExit, match="other columns"):
        run("baseline", *ONE, "--out", tmp_path / "old.csv")
    assert (tmp_path / "old.csv").read_text() == "arm,model\nbaseline,x\n"
    with pytest.raises(FileNotFoundError):
        run("baseline", *ONE, "--out", tmp_path / "missing" / "out.csv")
    assert router.sent == []


def test_saved_results_can_take_new_rows(run, tmp_path):
    """Every saved file has the runner's columns."""
    for name in EXPERIMENTS:
        saved = (EVALS_DIR / "results" / f"{name}.csv").read_bytes()
        out = tmp_path / f"{name}.csv"
        out.write_bytes(saved)
        run(name, *ONE[:-1], 1000, "--out", out)
        assert out.read_bytes().startswith(saved)
        assert {row["experiment"] for row in read(out)} == {name}


def test_one_errored_request_can_run_again_without_losing_any_row(run, router, tmp_path, capsys):
    out = tmp_path / "out.csv"

    def fail_one(payload):
        if "PNR" in payload["messages"][0]["content"]:
            return {"error": "overloaded"}
        return script(GREET, pick("Sam contract renewal"))(payload)

    router.reply = fail_one
    run("baseline", "--sizes", 100, "--repeats", 1, 2, "--ids", "Q05", "Q18", "--max-requests", 4, "--out", out)
    rows = read(out)
    assert sorted((r["repeat"], r["id"], r["outcome"]) for r in rows) == [
        ("1", "Q05", "correct"), ("1", "Q18", "error"), ("2", "Q05", "correct"), ("2", "Q18", "error")]
    assert all("overloaded" in r["error"] for r in rows if r["outcome"] == "error")
    assert "errors 2" in capsys.readouterr().out

    router.reply = script(GREET, pick(OWNER))
    sent = run("baseline", "--sizes", 100, "--repeats", 2, "--ids", "Q18", "--max-requests", 5, "--out", out)

    assert len(sent) == 2  # only that request: a greeting and a dispatch
    after = read(out)
    assert after[:4] == rows
    assert [(r["repeat"], r["id"], r["outcome"]) for r in after[4:]] == [("2", "Q18", "correct")]
    assert "errors 1" in capsys.readouterr().out  # the summary covers the whole file


def test_a_stopped_run_keeps_the_requests_it_already_routed(router, monkeypatch, tmp_path):
    from evals import run as runner

    def stop_at_the_second(payload):
        if "PNR" in payload["messages"][0]["content"]:
            raise KeyboardInterrupt
        return script(GREET, pick("Sam contract renewal"))(payload)

    router.reply = stop_at_the_second
    monkeypatch.setattr(runner, "PARALLEL", 1)
    out = tmp_path / "out.csv"
    with pytest.raises(KeyboardInterrupt):
        runner.cli(["baseline", "--sizes", "100", "--repeats", "1", "--ids", "Q05", "Q18", "--max-requests", "2",
                    "--out", str(out)])
    assert [(r["id"], r["outcome"]) for r in read(out)] == [("Q05", "correct")]


@pytest.mark.parametrize("env, expected", [
    ({}, "muse-spark-1.3 https://api.meta.ai/v1 0"),
    ({"EVAL_MODEL": "claude-sonnet-5-5", "EVAL_BASE_URL": "https://api.anthropic.com/v1", "EVAL_TEMPERATURE": "default"},
     "claude-sonnet-5-5 https://api.anthropic.com/v1 None"),
])
def test_the_router_model_and_provider_can_be_set_and_default_to_the_pinned_one(env, expected):
    """In a fresh process, because the runner reads them at import."""
    clean = {k: v for k, v in os.environ.items() if not k.startswith("EVAL_")}
    done = subprocess.run([sys.executable, "-c", "import evals.run as r; print(r.MODEL, r.BASE_URL, r.TEMPERATURE)"],
                          cwd=EVALS_DIR.parent, env={**clean, **env}, capture_output=True, text=True, check=True)
    assert done.stdout.split("\n")[-2] == expected
