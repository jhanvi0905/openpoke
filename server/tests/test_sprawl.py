"""Sprawl: 300 spellings of 50 names must leave 50 roster entries and 50 logs."""

import pytest

from eval_helpers import SPRAWL, dispatch, saved_entries, variants
from evals.roster_gen import filler_names
from server.services.execution.log_store import agent_slug


@pytest.fixture()
def counts(agent_stores, no_execution):
    names = [spelling for name in filler_names(seed=1)[:50] for spelling in variants(name)]
    slugs = {agent_slug(name) for name in names}
    assert (len(set(names)), len(slugs)) == (300, 50)
    assert all(result.success for result in dispatch(names))
    directory = agent_stores()
    return {
        "entries": saved_entries(directory),
        "slugs": len(slugs),
        "logs": len(list(directory.glob("*.log"))),
    }


def test_one_roster_entry_per_slug(counts):
    assert (counts["entries"] == counts["slugs"]) == SPRAWL["entries_equal_distinct_slugs"], counts


def test_one_log_per_roster_entry(counts):
    assert (counts["logs"] == counts["entries"]) == SPRAWL["logs_equal_entries"], counts
