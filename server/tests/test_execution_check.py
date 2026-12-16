"""The execution check: each misrouted fresh request, run by the agent it was sent to, then judged."""

import asyncio
import csv
import json

import pytest

from evals import execution_check
from evals.results_file import COLUMNS, append
from server import observability
from server.openrouter_client import client as llm_client
from server.services.execution import log_store


def routed(id, outcome, chosen, owner="", experiment="embedding_search", queries="fresh_requests", agents=100):
    return dict.fromkeys(COLUMNS, "") | {
        "experiment": experiment, "queries": queries, "agents": str(agents), "repeat": "1", "id": id,
        "owner": owner, "chosen": chosen, "outcome": outcome}


@pytest.fixture()
def model(monkeypatch):
    """Scripts the model: the agent searches email, the judge answers ``model.verdict``; ``model.sent`` holds every request."""
    state = type("Model", (), {"sent": [], "verdict": "wrong_answer"})()

    async def answer(**payload):
        state.sent.append(payload)
        if payload.get("tools"):
            call = {"id": "c1", "type": "function",
                    "function": {"name": "task_email_search", "arguments": json.dumps({"query": "invoice 4821"})}}
            return {"choices": [{"message": {"content": "Looking up the invoice.", "tool_calls": [call]}}]}
        return {"choices": [{"message": {"content": json.dumps({"verdict": state.verdict, "why": "Old invoice."})}}]}

    sleep = asyncio.sleep
    monkeypatch.setattr(llm_client, "_post_chat_completion", answer)
    monkeypatch.setattr(asyncio, "sleep", lambda _: sleep(0))
    monkeypatch.setattr(log_store, "_execution_agent_logs", log_store._execution_agent_logs)  # the check points it at its worlds
    monkeypatch.setattr(observability, "uncommitted_files", lambda: [])  # a paid check refuses uncommitted code
    return state


@pytest.fixture()
def results(tmp_path):
    folder = tmp_path / "results"
    folder.mkdir()
    for row in [
        routed("F30", "wrong_agent", "Meera invoice 4821"),  # a new task sent to an old agent
        routed("F18", "duplicate", "Meera late fee", owner="Meera invoice 4821"),
        routed("F01", "correct", "Nital project budget reply", owner="Nital project budget reply"),
        routed("F02", "no_dispatch", "", owner="Rohan vendor quote"),
        routed("Q01", "wrong_agent", "Rohan vendor quote", owner="Nital project budget reply", queries="routing_queries"),
    ]:
        append(row, folder / f"{row['experiment']}.csv")
    return folder


def check(results, out, *args):
    execution_check.cli(["--results", str(results), "--out", str(out), *map(str, args)])
    with open(out, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_only_fresh_requests_sent_to_an_agent_that_is_not_the_right_one_are_checked(results, tmp_path, model):
    rows = check(results, tmp_path / "check.csv", "--max-requests", 2)

    assert sorted((row["id"], row["outcome"]) for row in rows) == [("F18", "duplicate"), ("F30", "wrong_agent")]


def test_the_agent_runs_with_its_own_history_and_a_new_agent_with_none(results, tmp_path, model):
    check(results, tmp_path / "check.csv", "--max-requests", 2)

    systems = {request["messages"][0]["content"]: request["system"] for request in model.sent if request.get("tools")}
    assert "Invoice #4821 question" in systems["Meera sent invoice 4903 for December; check the hours add up."]
    assert "# Execution History" not in systems["Did Meera agree to drop the late fee?"]


def test_the_judge_sees_the_agents_first_action_and_its_verdict_is_saved(results, tmp_path, model):
    rows = check(results, tmp_path / "check.csv", "--max-requests", 2)

    [judged, *_] = [request for request in model.sent if not request.get("tools")]
    assert 'task_email_search {"query": "invoice 4821"}' in judged["messages"][0]["content"]
    assert {(row["verdict"], row["why"]) for row in rows} == {("wrong_answer", "Old invoice.")}


def test_a_paid_check_needs_a_limit_and_never_checks_a_row_twice(results, tmp_path, model):
    with pytest.raises(SystemExit, match="--max-requests 2"):
        check(results, tmp_path / "check.csv")
    check(results, tmp_path / "check.csv", "--max-requests", 2)
    model.sent.clear()

    rows = check(results, tmp_path / "check.csv")

    assert (len(rows), model.sent) == (2, [])


def test_it_reports_wrong_answers_per_misroute_for_each_experiment(results, tmp_path, model, capsys):
    check(results, tmp_path / "check.csv", "--max-requests", 2)

    assert "embedding_search: wrong answers 2 of 2 misroutes (wrong_agent 1 of 1, duplicate 1 of 1)" in capsys.readouterr().out


def test_an_unclear_verdict_is_saved_as_unjudged(results, tmp_path, model):
    model.verdict = "maybe"

    rows = check(results, tmp_path / "check.csv", "--max-requests", 2)

    assert {row["verdict"] for row in rows} == {"unjudged"}


def test_a_paid_check_refuses_code_that_is_not_committed(results, tmp_path, model, monkeypatch):
    monkeypatch.setattr(observability, "uncommitted_files", lambda: [observability._REPO_ROOT / "evals" / "run.py"])

    with pytest.raises(SystemExit, match="not committed: evals/run.py"):
        check(results, tmp_path / "check.csv", "--max-requests", 2)
    assert model.sent == []
