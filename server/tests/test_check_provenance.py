"""The provenance check rebuilds what the router was shown and compares it with saved rows. No model calls."""

import csv

import pytest

from evals import check_provenance
from evals.results_file import COLUMNS, RESULTS_DIR, load
from server.config import get_settings
from server.services.execution import log_store, roster


@pytest.fixture(autouse=True)
def restore(monkeypatch):
    """The check sets the experiment's settings and world, as the runner does; put them back afterwards."""
    settings = get_settings()
    for name in ("variant", "repeat", "seed", "router_roster", "router_search"):
        monkeypatch.setattr(settings, name, getattr(settings, name))
    monkeypatch.setattr(roster, "_agent_roster", roster._agent_roster)
    monkeypatch.setattr(log_store, "_execution_agent_logs", log_store._execution_agent_logs)


def saved(name, ids, agents="1000", repeat="1"):
    return [row for row in load(RESULTS_DIR / f"{name}.csv")
            if row["id"] in ids and row["agents"] == agents and row["repeat"] == repeat]


def check(tmp_path, rows):
    path = tmp_path / "rows.csv"
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return check_provenance.main(["--results", str(path), "--out", str(tmp_path / "out")]).splitlines()


def test_saved_rows_of_committed_code_match(tmp_path):
    # Q16 searched and missed its owner; Q19 searched and found it; Q01 was listed.
    lines = check(tmp_path, saved("short_list", {"Q01", "Q16", "Q19"}, repeat="2"))
    assert "  agents_listed: 3 of 3 rows match" in lines
    assert "  list_chars: 3 of 3 rows match" in lines
    assert "  owner_listed: 3 of 3 rows match" in lines
    assert "  owner_found: 2 of 2 rows match, 1 not applicable" in lines
    assert not [line for line in lines if "mismatch" in line]
    assert (tmp_path / "out" / "check.txt").read_text().splitlines() == lines


def test_a_value_the_code_could_not_have_produced_is_listed(tmp_path):
    [listed, missed] = saved("short_list", {"Q01", "Q16"})
    listed = {**listed, "list_chars": "1"}
    missed = {**missed, "owner_found": "True"}
    lines = check(tmp_path, [listed, missed])
    assert "  list_chars: 1 of 2 rows match" in lines
    assert ("  mismatch: routing_queries 1000 agents repeat 1 Q01 list_chars: saved 1, rebuilt "
            f"{saved('short_list', {'Q01'})[0]['list_chars']}") in lines
    assert "  mismatch: routing_queries 1000 agents repeat 1 Q16 owner_found: saved True, rebuilt False" in lines


def test_values_that_were_not_recorded_are_counted_apart(tmp_path):
    lines = check(tmp_path, saved("stricter_rule", {"Q01", "Q02"}))
    assert "  agents_listed: nothing to check, 2 not recorded" in lines


def test_a_fixed_prompt_change_gives_one_token_offset_from_the_baseline(tmp_path):
    ids = {"Q01", "Q02", "Q03"}
    rows = saved("baseline", ids) + saved("stricter_rule", ids)
    rows[-1] = {**rows[-1], "first_prompt_tokens": str(int(rows[-1]["first_prompt_tokens"]) + 5)}
    offsets = check_provenance.prompt_offsets(rows)
    assert offsets["stricter_rule"]["overall"] == [-10, -5]
    assert check_provenance.prompt_offsets(saved("baseline", ids) + saved("stricter_rule", ids))["stricter_rule"][
        "overall"] == [-10]
