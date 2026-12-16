"""T2: the list of agents shown to the interaction agent stays short and still holds the right one."""

import asyncio
import json
import re
from html import escape, unescape

import pytest
import tiktoken

from eval_helpers import T2, dispatch, saved_entries, variants
from evals.roster_gen import QUERIES, RECENT, make_world
from server.agents.interaction_agent.agent import prepare_message_with_history
from server.agents.interaction_agent.runtime import InteractionAgentRuntime
from server.config import get_settings
from server.services.conversation import get_conversation_log
from server.services.execution.log_store import agent_slug

SIZES = [10, 100, 1000]
EDITED = QUERIES["edited_agent"]["name"]


@pytest.fixture(autouse=True)
def ranked_as_shipped(monkeypatch):
    """T2 checks the list the app sends, so it ranks by meaning, the app's default; other tests use BM25."""
    monkeypatch.setattr(get_settings(), "router_search", "embedding")


@pytest.fixture()
def world(agent_stores, tmp_path):
    """Returns a function that builds a roster of ``n`` agents and gives their names, oldest first."""

    def build(n: int) -> list[str]:
        names = make_world(n, tmp_path, seed=1)
        agent_stores()
        return names

    return build


def active_agents(content: str) -> str:
    """The <active_agents> section of a prompt."""
    return re.search(r"<active_agents>\n(.*?)\n</active_agents>", content, re.S).group(1)


def shown_for(query: str) -> str:
    return active_agents(prepare_message_with_history(query, "")[0]["content"])


def listed(section: str) -> list[str]:
    """Slugs of the agents in a section, whatever else each entry carries."""
    return [agent_slug(unescape(name)) for name in re.findall(r'<agent\b[^>]*?\bname="([^"]*)"', section)]


def owned_queries(names: list[str]) -> list[dict]:
    return [query for query in QUERIES["queries"] if query["owner"] in names]


def recall(queries: list[dict], sections: list[str]) -> tuple[float, list[str]]:
    missed = [q["id"] for q, section in zip(queries, sections) if agent_slug(q["owner"]) not in listed(section)]
    return 1 - len(missed) / len(queries), missed


def baseline_list(names: list[str]) -> str:
    """Frozen copy of the list format at tag ``baseline``. Do not update it with the app."""
    return "\n".join(f'<agent name="{escape(name, quote=True)}" />' for name in names)


@pytest.mark.parametrize("n", SIZES)
def test_owners_are_old(world, n):
    names = world(n)
    assert len({agent_slug(name) for name in names}) == n
    assert EDITED in names
    assert owned_queries(names) and not owned_queries(names[-RECENT:])


@pytest.mark.parametrize("n", SIZES)
def test_owner_is_listed(world, n):
    queries = owned_queries(world(n))
    score, missed = recall(queries, [shown_for(query["text"]) for query in queries])
    assert score >= T2["recall_at_10_min"], f"recall {score:.2f}, missed {missed}"


@pytest.mark.parametrize("n", SIZES)
def test_edited_agent_is_found(world, n):
    queries = [query for query in owned_queries(world(n)) if query["owner"] == EDITED]
    _, missed = recall(queries, [shown_for(query["text"]) for query in queries])
    assert (not missed) == T2["edited_agent_found"], f"missed {missed}"


@pytest.mark.parametrize("n", SIZES)
def test_list_is_short(world, n):
    world(n)
    longest = max(len(listed(shown_for(query["text"]))) for query in QUERIES["queries"])
    assert 0 < longest <= T2["rendered_max"], f"{longest} agents listed"


def test_list_tokens_at_1000(world):
    names = world(1000)
    count = lambda text: len(tiktoken.get_encoding("o200k_base").encode(text))  # noqa: E731
    largest = max(count(shown_for(query["text"])) for query in QUERIES["queries"])
    ratio = largest / count(baseline_list(names))
    assert ratio <= T2["list_tokens_at_1000_max_ratio_vs_baseline"], f"{largest} tokens, {ratio:.2f} of baseline"


@pytest.mark.parametrize("n", SIZES)
def test_live_runtime_sends_the_short_list(world, sent_prompts, n):
    """The runtime builds the list itself, so check what it sends, not only the prompt builder."""
    queries = owned_queries(world(n))
    sections = []
    for query in queries:
        get_conversation_log().clear()
        sent_prompts.clear()
        assert asyncio.run(InteractionAgentRuntime().execute(query["text"])).success
        sections.append(active_agents(sent_prompts[0][1][0]["content"]))
    score, missed = recall(queries, sections)
    assert score >= T2["recall_at_10_min"], f"recall {score:.2f}, missed {missed}"
    longest = max(len(listed(section)) for section in sections)
    assert longest <= T2["rendered_max"], f"{longest} agents listed"


def test_variants_share_one_entry(agent_stores, no_execution):
    dispatch(variants(EDITED))
    entries = saved_entries(agent_stores())
    assert entries == T2["variants_to_entries"], f"{entries} entries"


def test_legacy_and_duplicate_rosters_load(agent_stores, no_execution):
    """Today's roster.json, repeats included, must keep loading with every agent reachable."""
    names = [EDITED, EDITED, EDITED.upper(), "Tokyo Restaurant Search"]
    (agent_stores() / "roster.json").write_text(json.dumps(names), encoding="utf-8")
    agent_stores()
    loaded = set(listed(shown_for("Any update?"))) == {agent_slug(name) for name in names}
    reused = not any(result.payload["new_agent_created"] for result in dispatch([EDITED, "Tokyo Restaurant Search"]))
    assert (loaded and reused) == T2["legacy_and_duplicate_rosters_load"]
