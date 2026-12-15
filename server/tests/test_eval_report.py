"""What report.py prints from saved results, without any model call."""

import csv

import pytest

from evals import report as report_module
from evals.roster_gen import QUERIES

REQUESTS = [(size, repeat, query) for size in (100, 1000) for repeat in (1, 2, 3) for query in QUERIES["queries"]]


def row(size, repeat, query, outcome="correct", **other):
    return {"experiment": "same_item", "queries": "routing_queries", "agents": size, "repeat": repeat,
            "id": query["id"], "owner": query["owner"] or "", "outcome": outcome, "searches": "", "owner_listed": "",
            "owner_found": "", "calls": 2, "first_prompt_tokens": 0 if outcome == "error" else 4000,
            "input_tokens": 0 if outcome == "error" else 9000, "app_commit": "abc1234", "app_prompt": "11111111", **other}


@pytest.fixture()
def report(tmp_path, capsys):
    """Returns a function that saves each list of rows as a results file and gives the printed lines."""

    def build(*files):
        for number, rows in enumerate(files):
            with open(tmp_path / f"{number}.csv", "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        report_module.main(tmp_path)
        return [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]

    return build


def results(changed=None, **other):
    """A full run, all correct except the outcomes in ``changed``."""
    return [row(size, repeat, query, (changed or {}).get((size, repeat, query["id"]), "correct"), **other)
            for size, repeat, query in REQUESTS]


def starting(lines, start):
    [line] = [line for line in lines if line.startswith(start)]
    return line


@pytest.fixture()
def saved(capsys):
    report_module.main()
    return [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]


@pytest.mark.parametrize("expected", [
    # From the decision records, which were written from the old reports.
    "baseline 100 agents existing tasks right 59/60 duplicates 0 N01/N02 wrong 2/6 errors 0",
    "baseline 1000 agents existing tasks right 60/60 duplicates 0 N01/N02 wrong 5/6 errors 0",
    "stricter_rule 100 agents existing tasks right 51/60 duplicates 9 N01/N02 wrong 0/6 errors 0",
    "stricter_rule 1000 agents existing tasks right 51/60 duplicates 9 N01/N02 wrong 0/6 errors 0",
    "bm25_search 100 agents existing tasks right 41/60 duplicates 19 N01/N02 wrong 0/6 errors 0",
    "bm25_search 1000 agents existing tasks right 33/60 duplicates 27 N01/N02 wrong 0/6 errors 0",
    "same_item 100 agents existing tasks right 56/60 duplicates 4 N01/N02 wrong 0/6 errors 0",
    "same_item 1000 agents existing tasks right 57/60 duplicates 2 N01/N02 wrong 1/6 errors 0",
    "short_list 100 agents existing tasks right 57/60 duplicates 3 N01/N02 wrong 3/6 errors 0",
    "short_list 1000 agents existing tasks right 54/60 duplicates 6 N01/N02 wrong 3/6 errors 0",
])
def test_the_saved_results_give_the_published_totals(saved, expected):
    starting(saved, expected)


@pytest.mark.parametrize("start, tokens", [
    ("baseline 100 ", "first prompt 4,242 tokens, all prompts not recorded"),
    ("baseline 1000 ", "first prompt 14,148 tokens, all prompts not recorded"),
    ("stricter_rule 1000 ", "all prompts 28,390 tokens"),
    ("bm25_search 100 ", "all prompts 10,679 tokens"),
    ("same_item 100 ", "all prompts 8,550 tokens"),
    ("short_list 1000 ", "first prompt 3,608 tokens, all prompts not recorded"),
])
def test_the_saved_results_give_the_published_tokens(saved, start, tokens):
    assert tokens in starting(saved, start)


def test_the_saved_results_explain_the_published_duplicates(saved):
    assert starting(saved, "bm25_search duplicates") == (
        "bm25_search duplicates: 22 right agent found by search, 5 right agent not found by search, 19 never searched")
    assert starting(saved, "short_list duplicates") == (
        "short_list duplicates: 1 right agent in the list, 8 right agent not found by search")


def test_the_saved_results_say_how_often_search_found_the_right_agent(saved):
    assert [line for line in saved if " search: " in line] == [
        "bm25_search search: found the right agent in 91 of 96 existing-task runs that searched",
        "short_list search: found the right agent in 12 of 20 existing-task runs that searched"]


def test_the_saved_held_out_requests_are_reported_apart(saved):
    assert "short_list held_out_queries: right 12/12 errors 0" in saved


def test_each_target_is_judged_at_each_size(report):
    lines = report(results({
        (100, 1, "Q01"): "wrong_agent", (100, 2, "Q01"): "wrong_agent",  # 58 right: just enough
        (1000, 1, "Q01"): "wrong_agent", (1000, 2, "Q01"): "wrong_agent", (1000, 3, "Q01"): "duplicate",
        (100, 1, "N01"): "wrong_agent", (1000, 1, "N01"): "wrong_agent", (1000, 1, "N02"): "wrong_agent"}))

    assert starting(lines, "same_item 100 agents") == (
        "same_item 100 agents existing tasks right 58/60 duplicates 0 N01/N02 wrong 1/6 errors 0 "
        "model calls 2.0 median first prompt 4,000 tokens, all prompts 9,000 tokens")
    assert starting(lines, "same_item targets") == (
        "same_item targets: right >= 58: 100 met, 1000 missed; duplicates <= 0: 100 met, 1000 missed; "
        "N01/N02 wrong <= 2: missed")


def test_errors_are_shown_and_leave_a_target_open_when_they_could_change_it(report):
    lines = report(results({
        (100, 1, "Q01"): "wrong_agent", (100, 2, "Q01"): "wrong_agent", (100, 3, "Q01"): "error",
        (1000, 1, "Q01"): "error", (1000, 1, "N01"): "error"}))

    assert "existing tasks right 57/59 duplicates 0 N01/N02 wrong 0/6 errors 1" in starting(lines, "same_item 100 agents")
    assert "N01/N02 wrong 0/5 errors 2" in starting(lines, "same_item 1000 agents")
    assert starting(lines, "same_item targets") == (
        "same_item targets: right >= 58: 100 open, 1000 met; duplicates <= 0: 100 open, 1000 open; N01/N02 wrong <= 2: met")


def test_running_an_errored_request_again_fills_its_place(report):
    query = QUERIES["queries"][0]
    lines = report([*results({(100, 1, query["id"]): "error"}), row(100, 1, query)])
    assert "existing tasks right 60/60 duplicates 0 N01/N02 wrong 0/6 errors 0" in starting(lines, "same_item 100 agents")


def test_running_an_answered_request_again_cannot_replace_its_answer(report):
    query = QUERIES["queries"][0]
    lines = report([*results({(100, 1, query["id"]): "duplicate"}), row(100, 1, query)])
    assert "existing tasks right 59/60 duplicates 1" in starting(lines, "same_item 100 agents")


def test_a_run_that_has_only_errors_so_far(report):
    lines = report([row(*REQUESTS[0], "error")])
    assert "existing tasks right 0/0 duplicates 0 N01/N02 wrong 0/0 errors 1" in starting(lines, "same_item 100 agents")
    assert "100 open, 1000 open" in starting(lines, "same_item targets")


def test_it_warns_when_results_come_from_different_app_versions(report, saved):
    def warnings(*files):
        return [line for line in report(*files) if line.startswith("Warning")]

    ours = results()
    assert warnings(ours, results(experiment="baseline")) == []
    [commit] = warnings(ours, results(experiment="baseline", app_commit="def5678"))
    assert "baseline: def5678" in commit and "same_item: abc1234" in commit and "prompt and tools are the same" in commit
    [prompt] = warnings(ours, results(experiment="baseline", app_commit="def5678", app_prompt="22222222"))
    assert "prompt or tools differ" in prompt
    [unknown] = warnings(ours, results(experiment="baseline", app_commit="not recorded", app_prompt="not recorded"))
    assert "baseline: not recorded" in unknown and "cannot be compared" in unknown
    assert warnings(results(app_commit="not recorded", app_prompt="not recorded")) == []
    assert [line for line in saved if line.startswith("Warning")] == []  # nothing recorded yet, so nothing to compare
