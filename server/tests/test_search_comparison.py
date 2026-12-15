"""The offline comparison of search methods: no model, no API key."""

import yaml

from evals.compare_search import compare
from evals.roster_gen import QUERIES


def by_id(rows: list[dict]) -> dict[str, dict]:
    return {row["id"]: row for row in rows}


def test_bm25_reproduces_the_short_list_misses_at_1000_agents(agent_stores, tmp_path):
    """ADR 0002: at 1,000 agents BM25 lists the owner for 17 of 20 requests, missing Q12, Q13 and Q16."""
    rows, _ = compare(QUERIES, sizes=[1000], seeds=[1], methods=["bm25"], work_dir=tmp_path)
    owned = [row for row in rows if row["owner"]]
    assert len(owned) == 20
    assert sorted(row["id"] for row in owned if not row["listed"]) == ["Q12", "Q13", "Q16"]


def test_ranks_the_queries_the_router_wrote(agent_stores, tmp_path):
    """Issue #17: "Nital" ranks "Nital weekend plans" last of the Nital agents, "Nital weekend" ranks it 1st,
    and BM25 never ranks "Alex Chen catering" for the team retreat."""
    searches = [
        {"agents": "1000", "repeat": "1", "id": "Q13", "owner": "Nital weekend plans", "searches": "Nital || Nital weekend"},
        {"agents": "1000", "repeat": "1", "id": "Q16", "owner": "Alex Chen catering", "searches": "team retreat gluten-free food"},
    ]
    _, ranks = compare(QUERIES, sizes=[1000], seeds=[1], methods=["bm25"], router_searches=searches, work_dir=tmp_path)
    found = {row["search"]: row["rank"] for row in ranks}
    assert 62 <= found["Nital"] <= 70
    assert found["Nital weekend"] == 1
    assert found["team retreat gluten-free food"] == "unranked"


def test_reports_where_the_traps_rank(agent_stores, tmp_path):
    rows, _ = compare(QUERIES, sizes=[1000], seeds=[1], methods=["bm25"], work_dir=tmp_path)
    assert by_id(rows)["N02"]["trap"] == "Nital project budget reply"
    assert by_id(rows)["N02"]["trap_rank"] == 1
    assert by_id(rows)["N01"]["trap"] == "Meera invoice 4821"


def test_runs_a_queries_file_with_its_own_agents(agent_stores, tmp_path):
    queries = {
        "owner_agents": [{"name": "Paris museum tickets", "first_task": "Book two Louvre tickets for Sunday."}],
        "edited_agent": {"name": "Paris museum tickets", "later_tasks": []},
        "queries": [{"id": "X01", "text": "Change the Louvre booking to Monday.", "owner": "Paris museum tickets"}],
    }
    path = tmp_path / "new.yaml"
    path.write_text(yaml.safe_dump(queries), encoding="utf-8")
    rows, _ = compare(yaml.safe_load(path.read_text()), sizes=[100], seeds=[1], methods=["bm25"], work_dir=tmp_path)
    assert [(row["id"], row["owner_rank"], row["listed"]) for row in rows] == [("X01", 1, True)]
