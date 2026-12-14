"""What summarise.py reports from the saved results, without any model call."""

import csv

import pytest

from evals.experiments.agent_search import summarise
from evals.roster_gen import QUERIES

REQUESTS = [(size, repeat, query) for size in (100, 1000) for repeat in (1, 2, 3) for query in QUERIES["queries"]]


def row(size, repeat, query, outcome="correct"):
    return {"arm": "same-item", "agents": size, "repeat": repeat, "id": query["id"], "owner": query["owner"] or "",
            "outcome": outcome, "searches": "", "owner_found": "", "input_tokens": 0 if outcome == "error" else 9000}


@pytest.fixture()
def report(tmp_path, capsys):
    """Returns a function that saves ``rows`` as the same-item results and gives the printed lines."""

    def build(rows):
        path = tmp_path / "results_same_item.csv"
        if rows:
            with open(path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        summarise.main(path)
        return [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]

    return build


def results(changed=None):
    """A full run, all correct except the outcomes in ``changed``."""
    return [row(size, repeat, query, (changed or {}).get((size, repeat, query["id"]), "correct"))
            for size, repeat, query in REQUESTS]


def starting(lines, start):
    [line] = [line for line in lines if line.startswith(start)]
    return line


def test_it_works_before_the_same_item_run(report):
    lines = report([])

    assert starting(lines, "rule 100 agents") == (
        "rule 100 agents existing tasks right 51/60 duplicates 9 N01/N02 wrong 0/6 errors 0 median input tokens 8,576")
    assert starting(lines, "baseline targets") == (
        "baseline targets: right >= 58/60: 100 met, 1000 met; duplicates 0: 100 met, 1000 met; N01/N02 wrong <= 2/12: missed")
    assert starting(lines, "rule targets") == (
        "rule targets: right >= 58/60: 100 missed, 1000 missed; duplicates 0: 100 missed, 1000 missed; "
        "N01/N02 wrong <= 2/12: met")
    assert "same-item: no results yet" in lines


def test_each_target_is_judged_at_each_size(report):
    lines = report(results({
        (100, 1, "Q01"): "wrong_agent", (100, 2, "Q01"): "wrong_agent",  # 58 right: just enough
        (1000, 1, "Q01"): "wrong_agent", (1000, 2, "Q01"): "wrong_agent", (1000, 3, "Q01"): "duplicate",
        (100, 1, "N01"): "wrong_agent", (1000, 1, "N01"): "wrong_agent", (1000, 1, "N02"): "wrong_agent"}))

    assert starting(lines, "same-item 100 agents") == (
        "same-item 100 agents existing tasks right 58/60 duplicates 0 N01/N02 wrong 1/6 errors 0 median input tokens 9,000")
    assert starting(lines, "same-item targets") == (
        "same-item targets: right >= 58/60: 100 met, 1000 missed; duplicates 0: 100 met, 1000 missed; "
        "N01/N02 wrong <= 2/12: missed")
    assert "same-item: 144 requests routed, 0 errored, 144 of 144 answered" in lines


def test_errors_are_shown_and_leave_a_target_open_when_they_could_change_it(report):
    lines = report(results({
        (100, 1, "Q01"): "wrong_agent", (100, 2, "Q01"): "wrong_agent", (100, 3, "Q01"): "error",
        (1000, 1, "Q01"): "error", (1000, 1, "N01"): "error"}))

    assert starting(lines, "same-item 100 agents") == (
        "same-item 100 agents existing tasks right 57/59 duplicates 0 N01/N02 wrong 0/6 errors 1 median input tokens 9,000")
    assert "N01/N02 wrong 0/5 errors 2" in starting(lines, "same-item 1000 agents")
    assert starting(lines, "same-item targets") == (
        "same-item targets: right >= 58/60: 100 open, 1000 met; duplicates 0: 100 open, 1000 open; N01/N02 wrong <= 2/12: met")
    assert "same-item: 144 requests routed, 3 errored, 141 of 144 answered" in lines


def test_running_an_errored_request_again_fills_its_place(report):
    query = QUERIES["queries"][0]
    lines = report([*results({(100, 1, query["id"]): "error"}), row(100, 1, query)])

    assert "existing tasks right 60/60" in starting(lines, "same-item 100 agents")
    assert "same-item: 145 requests routed, 1 errored, 144 of 144 answered" in lines


def test_running_an_answered_request_again_cannot_replace_its_answer(report):
    query = QUERIES["queries"][0]
    lines = report([*results({(100, 1, query["id"]): "duplicate"}), row(100, 1, query)])

    assert "existing tasks right 59/60 duplicates 1" in starting(lines, "same-item 100 agents")


def test_it_reports_a_run_that_has_only_errors_so_far(report):
    lines = report([row(*REQUESTS[0], "error")])

    assert "existing tasks right 0/0 duplicates 0 N01/N02 wrong 0/0 errors 1" in starting(lines, "same-item 100 agents")
    assert "same-item: 1 requests routed, 1 errored, 0 of 144 answered" in lines
