"""What report.py prints from saved results, without any model call."""

import csv

import pytest
import yaml

from evals import report as report_module
from evals.roster_gen import EVALS_DIR, QUERIES

REQUESTS = [(size, repeat, query) for size in (100, 1000) for repeat in (1, 2, 3) for query in QUERIES["queries"]]


def row(size, repeat, query, outcome="correct", **other):
    return {"experiment": "same_item", "queries": "routing_queries", "agents": size, "repeat": repeat,
            "id": query["id"], "owner": query["owner"] or "", "outcome": outcome, "chosen": "", "searches": "", "owner_listed": "",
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
        "embedding_search unseen_requests search: found the right agent in 22 of 23 existing-task runs that searched",
        "short_list search: found the right agent in 12 of 20 existing-task runs that searched",
        "short_list unseen_requests search: found the right agent in 23 of 41 existing-task runs that searched"]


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


def test_a_rerun_in_its_own_file_is_reported_beside_the_first_run(tmp_path, capsys):
    query = QUERIES["queries"][0]
    for name, rows in {"same_item": results(), "same_item_rerun": results({(100, 1, query["id"]): "duplicate"})}.items():
        with open(tmp_path / f"{name}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    report_module.main(tmp_path)
    lines = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    assert "existing tasks right 60/60 duplicates 0" in starting(lines, "same_item 100 agents")
    assert "existing tasks right 59/60 duplicates 1" in starting(lines, "same_item_rerun 100 agents")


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
    [saved_warning] = [line for line in saved if line.startswith("Warning")]  # older runs recorded no version
    assert "not recorded" in saved_warning and "baseline_rerun: 08c5e5e" in saved_warning


QUERY = {query["id"]: query for query in QUERIES["queries"]}


def wrong(query_id, outcome, chosen, size=1000, repeat=1, **other):
    return row(size, repeat, QUERY[query_id], outcome, chosen=chosen, **{"trace_url": "https://lf/t1", **other})


def test_every_wrong_answer_is_listed_with_its_cause(report):
    lines = report([
        row(100, 1, QUERY["Q01"], chosen=QUERY["Q01"]["owner"], trace_url=""),
        wrong("Q16", "duplicate", "Team retreat food", owner_listed="False", searches="retreat food", owner_found="False"),
        wrong("Q13", "duplicate", "Nital Sunday", owner_listed="False"),  # never searched
        wrong("Q19", "duplicate", "Mom reminder evening", owner_listed="True", searches="mother", owner_found="True"),
        wrong("Q05", "wrong_agent", "Meera invoice 4821", owner_listed="False", searches="pnr", owner_found="True"),
        wrong("N02", "wrong_agent", "Nital project budget reply", trace_url=""),
        wrong("Q12", "duplicate", "New one", owner_listed="not recorded", searches="not recorded",
              owner_found="not recorded", trace_url="not recorded"),
        wrong("Q18", "error", "", owner_listed="False"),  # an error is not an answer
    ])

    start = lines.index("same_item wrong answers: 6")
    assert lines[start + 1:start + 10] == [
        "| request | agents | repeat | should go to | chose | owner listed? | searched for | owner found? | cause | trace |",
        "|---|---|---|---|---|---|---|---|---|---|",
        f"| Q13 | 1000 | 1 | {QUERY['Q13']['owner']} | Nital Sunday | no | never | not searched | retrieval | https://lf/t1 |",
        f"| Q16 | 1000 | 1 | {QUERY['Q16']['owner']} | Team retreat food | no | retreat food | no | retrieval | https://lf/t1 |",
        "| N02 | 1000 | 1 | a new agent | Nital project budget reply | n/a | never | n/a | decision | none |",
        f"| Q05 | 1000 | 1 | {QUERY['Q05']['owner']} | Meera invoice 4821 | no | pnr | yes | decision | https://lf/t1 |",
        f"| Q12 | 1000 | 1 | {QUERY['Q12']['owner']} | New one | yes | not recorded | not recorded | decision "
        "| not recorded |",  # same_item showed every agent
        f"| Q19 | 1000 | 1 | {QUERY['Q19']['owner']} | Mom reminder evening | yes | mother | yes | decision | https://lf/t1 |",
        "same_item causes: retrieval 2 (Q13 ×1, Q16 ×1); decision 4 (N02 ×1, Q05 ×1, Q12 ×1, Q19 ×1)",
    ]


def test_a_run_without_wrong_answers_has_no_table(report):
    assert not any("wrong answers" in line for line in report(results()))


def test_the_saved_short_list_wrong_answers_match_the_hand_analysis(saved):
    """Issue #11 found these by hand: four requests cause all 15 wrong answers."""
    assert starting(saved, "short_list causes: ") == (
        "short_list causes: retrieval 8 (Q13 ×2, Q16 ×6); decision 7 (N02 ×6, Q19 ×1)")


def test_each_run_is_named_with_its_config_version(report):
    lines = report(results(run_id="same_item-20261216T090000-abc1234", config_version="111111111111",
                            model="muse-spark-1.3", model_returned="muse-spark-1.3"))
    assert "same_item runs: same_item-20261216T090000-abc1234 (config 111111111111)" in lines
    assert not [line for line in lines if "model_returned" in line]


def test_it_warns_when_the_provider_answered_with_another_model(report):
    rows = results(model="muse-spark-1.3", model_returned="muse-spark-1.3")
    rows[3] = {**rows[3], "model_returned": "muse-spark-1.2"}
    [warning] = [line for line in report(rows) if "model_returned" in line]
    assert warning == "Warning: same_item asked for muse-spark-1.3, but 1 rows have model_returned muse-spark-1.2"


FRESH = yaml.safe_load((EVALS_DIR / "requests" / "fresh_requests.yaml").read_text(encoding="utf-8"))["queries"]
PAIRED = "paired fresh_requests: embedding_search vs baseline, 100 agents:"


def paired_run(experiment, runs=None, **other):
    """A full run of the fresh requests, all correct except ``runs``: (size, id) -> the outcomes of repeats 1 to 3."""
    return [row(size, repeat, query, (runs or {}).get((size, query["id"]), ["correct"] * 3)[repeat - 1],
                experiment=experiment, queries="fresh_requests", **other)
            for size in (100, 1000) for repeat in (1, 2, 3) for query in FRESH]


def test_paired_scores_each_request_by_the_majority_of_its_runs(report):
    one_of_three = {(100, "F01"): ["duplicate", "correct", "correct"]}
    lines = report(paired_run("baseline"), paired_run("embedding_search", one_of_three))
    assert starting(lines, PAIRED).endswith("wrong 0 vs 0 (<= 1) met; new tasks to old agents 0 vs 0 (<= 0) met; "
                                            "duplicates 0 vs 0; searched and chose nothing 0 vs 0; unanswered 0 vs 0")


def test_paired_allows_one_more_wrong_request_than_the_baseline(report):
    wrong = {(100, qid): ["wrong_agent"] * 3 for qid in ("F01", "F02", "F03")}
    lines = report(paired_run("baseline", {(100, "F01"): ["wrong_agent"] * 3}),
                   paired_run("embedding_search", {key: wrong[key] for key in list(wrong)[:2]}),
                   paired_run("short_list", wrong))
    assert "wrong 2 vs 1 (<= 2) met" in starting(lines, PAIRED)
    assert "wrong 3 vs 1 (<= 2) missed" in starting(lines, "paired fresh_requests: short_list vs baseline, 100 agents:")


def test_paired_allows_no_more_new_tasks_sent_to_old_agents(report):
    lines = report(paired_run("baseline"), paired_run("embedding_search", {(100, "F30"): ["wrong_agent"] * 3}))
    assert "wrong 1 vs 0 (<= 1) met; new tasks to old agents 1 vs 0 (<= 0) missed" in starting(lines, PAIRED)


def test_paired_reports_duplicates_and_searching_then_choosing_nothing_apart(report):
    runs = {(100, "F01"): ["duplicate"] * 3, (100, "F02"): ["no_dispatch"] * 3}
    lines = report(paired_run("baseline"), paired_run("embedding_search", runs, searches="Rohan vendor quote"))
    assert "wrong 1 vs 0 (<= 1) met" in starting(lines, PAIRED)  # the duplicate is not wrong; choosing nothing is
    assert "duplicates 1 vs 0; searched and chose nothing 1 vs 0" in starting(lines, PAIRED)


def test_paired_is_open_while_a_request_has_no_answer(report):
    lines = report(paired_run("baseline"), paired_run("embedding_search", {(100, "F05"): ["error"] * 3}))
    assert starting(lines, PAIRED).startswith(f"{PAIRED} wrong 0 vs 0 (<= 1) open")
    assert "unanswered 1 vs 0" in starting(lines, PAIRED)


def test_paired_requests_are_not_judged_by_the_fixed_targets(report):
    lines = report(paired_run("baseline"), paired_run("embedding_search"))
    assert not [line for line in lines if "fresh_requests targets:" in line]
