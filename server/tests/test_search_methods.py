"""The three ways of ranking agents for a query: BM25, embeddings and hybrid. A stub embedder stands in for the model."""

import subprocess
import sys
from pathlib import Path

from server.services.execution.agent_search import AgentCard, rank_cards

ROOT = Path(__file__).resolve().parents[2]


def stub_embedder(vectors: dict[str, list[float]], seen: list[str] | None = None):
    """Gives each text the vector of the first key it contains, so a test decides what means the same."""

    def embed(texts: list[str]) -> list[list[float]]:
        if seen is not None:
            seen.extend(texts)
        return [vectors[next(key for key in vectors if key in text)] for text in texts]

    return embed


WEEKEND = AgentCard("Nital weekend plans", "Reply to Nital's 'Weekend plans' email saying Saturday works.", "Done.")
BUDGET = AgentCard("Nital project budget reply", "Draft a reply to Nital's budget thread.", "Done.")
HIKE = AgentCard("Jordan hike", "Ask Jordan for the trailhead.", "Done.")


def test_embeddings_find_an_agent_that_shares_no_word_with_the_query():
    embed = stub_embedder({"weekend": [1.0, 0.1], "budget": [0.0, 1.0], "hike": [0.5, 0.5], "Sunday": [1.0, 0.0]})
    ranked = rank_cards("Sunday is better", [BUDGET, HIKE, WEEKEND], "embedding", embed)
    assert [card.name for card in ranked] == ["Nital weekend plans", "Jordan hike", "Nital project budget reply"]


def test_bm25_leaves_out_agents_that_share_no_word():
    assert rank_cards("Sunday is better", [BUDGET, HIKE, WEEKEND], "bm25") == []


def test_embeddings_read_name_purpose_and_status():
    seen: list[str] = []
    card = AgentCard("Lunch with Alex", "Accept the 1pm lunch.", "Booked for Friday.")
    rank_cards("lunch", [card], "embedding", stub_embedder({"": [1.0]}, seen))
    assert any(all(part in text for part in (card.name, card.purpose, card.status)) for text in seen)


def test_hybrid_fuses_ranks_with_k_60():
    """Worked example. BM25: A, B. Embeddings: C, B, D, A.

    With k = 60, B (2nd and 2nd: 2/62 = 0.03226) beats A (1st and 4th: 1/61 + 1/64 = 0.03202).
    With a small k, A would win.
    """
    a = AgentCard("Card A", "alpha beta")
    b = AgentCard("Card B", "alpha")
    c = AgentCard("Card C", "gamma")
    d = AgentCard("Card D", "delta")
    cards = [a, b, c, d]
    assert rank_cards("alpha beta", cards, "bm25") == [a, b]
    embed = stub_embedder({
        "Card C": [1.0, 0.0], "Card B": [0.9, 0.44], "Card D": [0.6, 0.8], "Card A": [0.0, 1.0],
        "alpha beta": [1.0, 0.0],
    })
    assert rank_cards("alpha beta", cards, "embedding", embed) == [c, b, d, a]
    assert rank_cards("alpha beta", cards, "hybrid", embed) == [b, a, c, d]


def test_no_agents_rank_nothing():
    embed = stub_embedder({"": [1.0]})
    assert all(rank_cards("anything", [], method, embed) == [] for method in ("bm25", "embedding", "hybrid"))


def test_the_app_never_loads_the_embedding_model_for_bm25():
    script = (
        "import sys\n"
        "from server.services.execution.agent_search import AgentCard, rank_cards, search_cards\n"
        "rank_cards('budget', [AgentCard('budget reply')], 'bm25')\n"
        "print('fastembed' in sys.modules)\n"
    )
    out = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "False"
