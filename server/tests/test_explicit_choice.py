"""explicit_choice: the router picks one listed agent or NEW, with similar past routing decisions as examples."""

import json
import re
import zlib

import pytest

from evals import manifest
from evals.experiments import explicit_choice
from evals.results_file import RESULTS_DIR, load
from server.services.execution import agent_search
from test_eval_run import router, run  # noqa: F401

FRESH = ("--queries", "evals/requests/fresh_requests.yaml", "--sizes", 100, "--repeats", 1, "--max-requests", 1)


def words_embedder(texts: list[str]) -> list[list[float]]:
    """Texts that share words get similar vectors, and the same ones in every run."""
    vectors = []
    for text in texts:
        vector = [0.0] * 32
        for word in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(word.encode()) % 32] += 1.0
        vectors.append(vector)
    return vectors


@pytest.fixture(autouse=True)
def no_model(monkeypatch):
    monkeypatch.setattr(agent_search, "_model_embedder", lambda: words_embedder)


def decisions(block: str) -> list[dict]:
    return [dict(re.findall(r'(\w+)="([^"]*)"', line)) for line in block.splitlines() if line.startswith("<decision ")]


def test_the_router_sees_three_past_decisions_between_the_agent_list_and_the_request(run, tmp_path):
    [first, _] = run("explicit_choice", *FRESH, "--ids", "F30", "--out", tmp_path / "out.csv")

    content = first["messages"][0]["content"]
    block = re.search(r"</active_agents>\n\n(<past_routing_decisions>\n.*\n</past_routing_decisions>)\n\n<new_user_message>",
                      content, re.S).group(1)
    assert len(decisions(block)) == 3
    assert "NEW: " in first["system"]


def test_the_examples_cover_both_outcomes_even_when_the_closest_are_all_reuse():
    shown = decisions(explicit_choice.past_decisions("Tell Nital the project budget reply is fine."))

    assert len(shown) == 3
    assert {"NEW"} < {decision["choice"] for decision in shown}
    assert all(decision.get("reason") for decision in shown if decision["choice"] == "NEW")


def test_a_request_is_never_its_own_example():
    text = "How much is the supplier asking for?"  # Q12

    assert text not in [decision["request"] for decision in decisions(explicit_choice.past_decisions(text))]


def test_examples_are_labelled_requests_already_routed_and_never_faulty_or_fresh():
    routed = {(row["queries"], row["id"]) for path in RESULTS_DIR.glob("*.csv") for row in load(path)}

    assert {(queries, query["id"]) for queries, query in explicit_choice.PAST} <= routed
    assert not {query["id"] for _, query in explicit_choice.PAST} & explicit_choice.FAULTY
    assert "fresh_requests" not in {queries for queries, _ in explicit_choice.PAST}


def test_the_manifest_records_how_the_examples_are_chosen(run, tmp_path):
    run("explicit_choice", *FRESH, "--ids", "F30", "--out", tmp_path / "out.csv")
    written = [json.loads(path.read_text()) for path in manifest.MANIFESTS_DIR.glob("explicit_choice-*.json")
               if not path.name.endswith(".done.json")]

    assert written and all("def past_decisions" in run["config"]["examples"] for run in written)
