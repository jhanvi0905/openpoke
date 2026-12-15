"""Pick the few agents worth showing the interaction agent, out of the whole roster."""

import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple

from ...config import get_settings
from ...logging_config import logger
from .log_store import agent_slug, get_execution_agent_logs
from .roster import get_agent_roster

RELEVANT = 5  # best matches for the current message, and the size of a search result
RECENT = 5
RRF_K = 60  # reciprocal rank fusion: the usual constant, so one list's top places cannot outvote the other
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

Method = Literal["bm25", "embedding", "hybrid"]
Embedder = Callable[[list[str]], Sequence[Sequence[float]]]


@dataclass(frozen=True)
class AgentCard:
    """What the interaction agent sees of one agent."""

    name: str
    purpose: str = ""  # first sentence of its first request
    status: str = ""  # first sentence of its latest reply


class ShortList(NamedTuple):
    listed: list[AgentCard]
    hidden: int  # how many agents the list leaves out
    search_method: Method  # the method that ranked the matches: BM25 when the model failed


class Found(NamedTuple):
    cards: list[AgentCard]
    search_method: Method


def shortlist_agents(message: str) -> ShortList:
    """The best matches for ``message``, then the agents used last, and how many agents that leaves out.

    Likeliest first in both parts.
    """
    cards = _load_cards()
    matches, method = _best_matches(message, cards)
    listed = list(dict.fromkeys(matches + _used_last(cards)))
    return ShortList(listed, len(cards) - len(listed), method)


def _used_last(cards: list[AgentCard]) -> list[AgentCard]:
    """The ``RECENT`` agents whose logs were written to last, latest first.

    By the log file's modification time, which every append updates. An agent without a log counts
    as oldest, and of two equal times the later in roster.json counts as newer.
    """
    logs = get_execution_agent_logs()

    def last_write(place: int) -> tuple[int, int]:
        version = logs.version(cards[place].name)
        return (version[1] if version else -1, place)

    latest = sorted(range(len(cards)), key=last_write, reverse=True)[:RECENT]
    return [cards[place] for place in latest]


def search_cards(query: str) -> Found:
    """The agents that best match ``query``, out of all of them. Reads files, never writes."""
    return Found(*_best_matches(query, _load_cards()))


def _load_cards() -> list[AgentCard]:
    """One card per agent, oldest first. Old rosters can repeat a name or hold several spellings of it."""
    # Not roster.load(), which creates a missing file.
    names: dict[str, str] = {}
    for name in get_agent_roster().get_agents():
        names.setdefault(agent_slug(name), name or "agent")
    return [_load_card(name) for name in names.values()]


# Reading 1,000 long logs takes over a second, so each card is kept until its log changes.
_card_cache: dict[str, tuple[tuple[str, int, int], AgentCard]] = {}


def _load_card(name: str) -> AgentCard:
    logs = get_execution_agent_logs()
    version = logs.version(name)  # before reading, so a log that grows meanwhile is read again next time
    if version is None:
        return AgentCard(name)
    path = version[0]
    cached = _card_cache.get(path)
    if cached and cached[0] == version and cached[1].name == name:
        return cached[1]

    entries = list(logs.iter_entries(name))
    requests = [payload for tag, _, payload in entries if tag == "agent_request"]
    replies = [payload for tag, _, payload in entries if tag == "agent_response"]
    card = AgentCard(
        name,
        purpose=_first_sentence(requests[0]) if requests else "",
        status=_first_sentence(replies[-1]) if replies else "",
    )
    if entries:  # a failed read also gives no entries, and must be tried again
        _card_cache[path] = version, card
    return card


def _first_sentence(text: str) -> str:
    """At most 20 words and 200 characters, so one long link cannot fill the prompt."""
    return " ".join(re.split(r"(?<=[.!?])\s", text.strip())[0].split()[:20])[:200]


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.lower())


def _best_matches(query: str, cards: list[AgentCard]) -> tuple[list[AgentCard], Method]:
    """The ``RELEVANT`` best, ranked as ROUTER_SEARCH says, and the method used.

    The model is optional, so if it cannot load or fails, BM25 ranks instead and the turn goes on.
    """
    method: Method = get_settings().router_search  # type: ignore[assignment]
    if method != "bm25":
        try:
            return rank_cards(query, cards, method)[:RELEVANT], method
        except Exception as exc:
            _warn_once(f"ROUTER_SEARCH={method} failed, so agents are ranked by BM25 instead: {exc!r}")
    return rank_cards(query, cards, "bm25")[:RELEVANT], "bm25"


_warned = False


def _warn_once(text: str) -> None:
    """Once per process, so a missing model does not fill the log every turn."""
    global _warned
    if not _warned:
        _warned = True
        logger.warning(text)


def rank_cards(query: str, cards: list[AgentCard], method: Method, embed: Embedder | None = None) -> list[AgentCard]:
    """Every card ``method`` ranks for ``query``, best first. Equal scores keep roster order.

    BM25 leaves out cards that share no word with the query; embeddings and hybrid rank them all.
    ``embed`` turns texts into vectors; by default the local model, loaded on first use.
    """
    if method == "bm25":
        order = _bm25_order(query, cards)
    elif method == "embedding":
        order = _embedding_order(query, cards, embed or _model_embedder())
    elif method == "hybrid":
        order = _fused([_bm25_order(query, cards), _embedding_order(query, cards, embed or _model_embedder())])
    else:
        raise ValueError(f"unknown search method {method!r}")
    return [cards[i] for i in order]


def _card_text(card: AgentCard) -> str:
    """What every method reads of a card: its purpose, status and name."""
    return f"{card.purpose} {card.status} {card.name}"


def _bm25_order(query: str, cards: list[AgentCard]) -> list[int]:
    """Rank by BM25 over name, purpose and status (BM25Okapi: k1 1.5, b 0.75, epsilon 0.25)."""
    if not cards:
        return []
    documents = [Counter(_words(_card_text(card))) for card in cards]
    lengths = [sum(document.values()) for document in documents]
    average = sum(lengths) / len(lengths)
    containing: dict[str, list[int]] = defaultdict(list)
    for i, document in enumerate(documents):
        for word in document:
            containing[word].append(i)

    idf = {
        word: math.log(len(cards) - len(found) + 0.5) - math.log(len(found) + 0.5)
        for word, found in containing.items()
    }
    # A word in half the agents or more gets a small weight. In a tiny roster that is every word,
    # so the weight must stay above zero or nothing would ever match.
    floor = max(0.25 * sum(idf.values()) / len(idf), 0.01) if idf else 0
    scores: dict[int, float] = defaultdict(float)
    for word in _words(query):
        weight = idf[word] if idf.get(word, 0) > 0 else floor
        for i in containing.get(word, ()):
            count = documents[i][word]
            scores[i] += weight * count * 2.5 / (count + 1.5 * (0.25 + 0.75 * lengths[i] / average))
    # Sorting by place first means that equal scores keep roster order.
    return sorted(sorted(scores), key=lambda i: -scores[i])


def _embedding_order(query: str, cards: list[AgentCard], embed: Embedder) -> list[int]:
    """Rank every card by the cosine similarity of its text to the query."""
    if not cards:
        return []
    query_vector, *card_vectors = embed([query] + [_card_text(card) for card in cards])
    similarity = [_cosine(query_vector, vector) for vector in card_vectors]
    return sorted(range(len(cards)), key=lambda i: -similarity[i])


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


def _fused(orders: list[list[int]]) -> list[int]:
    """Reciprocal rank fusion: each list gives a card 1 / (RRF_K + its place), counted from 1."""
    scores: dict[int, float] = defaultdict(float)
    for order in orders:
        for place, i in enumerate(order, start=1):
            scores[i] += 1 / (RRF_K + place)
    return sorted(sorted(scores), key=lambda i: -scores[i])


_model: Embedder | None = None
_model_error: Exception | None = None  # why the model could not load; it is not tried again until a restart


def _model_embedder() -> Embedder:
    """The local embedding model, loaded on first use. fastembed is in requirements-search.txt, not the default install.

    A failed load is remembered, so a missing package or download costs one turn, not every turn.
    """
    global _model, _model_error
    if _model_error is not None:
        raise _model_error
    if _model is None:
        try:
            from fastembed import TextEmbedding

            model = TextEmbedding(EMBEDDING_MODEL)
        except Exception as exc:
            _model_error = exc
            raise
        vectors: dict[str, list[float]] = {}  # a text always gets the same vector, so each is embedded once

        def embed(texts: list[str]) -> list[list[float]]:
            missing = list(dict.fromkeys(text for text in texts if text not in vectors))
            for text, vector in zip(missing, model.embed(missing)):
                vectors[text] = vector.tolist()
            return [vectors[text] for text in texts]

        _model = embed
    return _model
