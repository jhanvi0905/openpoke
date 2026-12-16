"""Pick the few agents worth showing the interaction agent, out of the whole roster."""

import math
import re
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

from ...config import SEARCH_METHODS, SearchMethod, get_settings
from ...logging_config import logger
from .log_store import LogVersion, agent_slug, get_execution_agent_logs
from .roster import get_agent_roster

RELEVANT = 5  # best matches for the current message, and the size of a search result
RECENT = 5
RRF_K = 60  # reciprocal rank fusion: the usual constant, so one list's top places cannot outvote the other
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RETRY_AFTER = 600  # seconds before a model that could not load is tried again

Method = SearchMethod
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
        return (version.modified_ns if version else -1, place)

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


@dataclass
class _Cached:
    version: LogVersion | None  # the log's, when the card was read; None: no log
    card: AgentCard
    vector: Sequence[float] | None = None  # the card's text embedded, once a ranking by meaning needs it
    embedder: Embedder | None = None  # what made the vector: the model, or a stub in tests


# Reading 1,000 long logs takes over a second, and embedding 1,000 cards longer, so each card and its
# vector are kept until its log changes. One entry per agent, by slug, as the logs are.
_card_cache: dict[str, _Cached] = {}
_cache_lock = threading.Lock()  # turns rank in worker threads, so two can read and fill the cache at once


def _load_card(name: str) -> AgentCard:
    logs = get_execution_agent_logs()
    version = logs.version(name)  # before reading, so a log that grows meanwhile is read again next time
    slug = agent_slug(name)
    with _cache_lock:
        cached = _card_cache.get(slug)
        if cached and cached.version == version and cached.card.name == name:
            return cached.card
    if version is None:
        card = AgentCard(name)
        with _cache_lock:
            _card_cache[slug] = _Cached(version, card)
        return card

    entries = list(logs.iter_entries(name))
    requests = [payload for tag, _, payload in entries if tag == "agent_request"]
    replies = [payload for tag, _, payload in entries if tag == "agent_response"]
    card = AgentCard(
        name,
        purpose=_first_sentence(requests[0]) if requests else "",
        status=_first_sentence(replies[-1]) if replies else "",
    )
    if entries:  # a failed read also gives no entries, and must be tried again
        with _cache_lock:
            _card_cache[slug] = _Cached(version, card)
    return card


def _first_sentence(text: str) -> str:
    """At most 20 words and 200 characters, so one long link cannot fill the prompt."""
    return " ".join(re.split(r"(?<=[.!?])\s", text.strip())[0].split()[:20])[:200]


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.lower())


def _best_matches(query: str, cards: list[AgentCard]) -> tuple[list[AgentCard], Method]:
    """The ``RELEVANT`` best, ranked as ROUTER_SEARCH says, and the method used.

    The model is optional, so if it cannot load or fails, BM25 ranks instead and the turn goes on.
    Any other error is a bug, and is raised.
    """
    method = get_settings().router_search
    if method != "bm25":
        try:
            return rank_cards(query, cards, method)[:RELEVANT], method
        except MODEL_ERRORS as exc:
            reason = exc.__cause__ or exc
            _warn_once(reason, f"ROUTER_SEARCH={method} failed, so agents are ranked by BM25 instead: {reason!r}")
    return rank_cards(query, cards, "bm25")[:RELEVANT], "bm25"


_warned: set[tuple[type, str]] = set()
_warned_lock = threading.Lock()


def _warn_once(reason: BaseException, text: str) -> None:
    """Once per distinct error, so a missing model does not fill the log every turn, but a new failure shows."""
    with _warned_lock:
        key = (type(reason), str(reason))
        if key in _warned:
            return
        _warned.add(key)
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
    [query_vector] = embed([query])  # never kept: it is the user's message, or a search for it
    card_vectors = _card_vectors(cards, embed)
    similarity = [_cosine(query_vector, vector) for vector in card_vectors]
    return sorted(range(len(cards)), key=lambda i: -similarity[i])


def _card_vectors(cards: list[AgentCard], embed: Embedder) -> list[Sequence[float]]:
    """Each card's text embedded: from the card cache when ``embed`` made it for this very card, else now."""
    found: dict[int, Sequence[float]] = {}
    with _cache_lock:
        for i, card in enumerate(cards):
            cached = _card_cache.get(agent_slug(card.name))
            if cached and cached.card == card and cached.embedder is embed and cached.vector is not None:
                found[i] = cached.vector
    missing = [i for i in range(len(cards)) if i not in found]
    if missing:
        vectors = list(embed([_card_text(cards[i]) for i in missing]))  # outside the lock: it can take a while
        with _cache_lock:
            for i, vector in zip(missing, vectors):
                found[i] = vector
                cached = _card_cache.get(agent_slug(cards[i].name))
                if cached and cached.card == cards[i]:
                    cached.vector, cached.embedder = vector, embed
    return [found[i] for i in range(len(cards))]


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


class EmbeddingUnavailable(RuntimeError):
    """The embedding model could not load, or could not embed: fastembed and onnxruntime raise many kinds."""


# What the model failing looks like, and all that falls back to BM25: a missing package, a missing or
# broken download, the runtime failing, or the remembered load error.
MODEL_ERRORS = (ImportError, OSError, RuntimeError)

_model: Embedder | None = None
_model_error: Exception | None = None  # why the model could not load; not tried again until RETRY_AFTER has passed
_model_failed_at = 0.0
_clock = time.monotonic  # tests put their own clock here
_model_lock = threading.Lock()  # so turns at the same time load the model once


def embedding_unavailable() -> str | None:
    """Why the embedding model cannot be used, or None when it loads. Loads it, if it has not loaded yet."""
    try:
        _model_embedder()
    except MODEL_ERRORS as exc:
        return str(exc)
    return None


def _model_embedder() -> Embedder:
    """The local embedding model, loaded on first use. fastembed is in requirements.txt; the model downloads on first use.

    A failed load is remembered for ``RETRY_AFTER`` seconds, so a missing package or download costs one
    turn in ten minutes, not every turn, and a network that comes back needs no restart.
    """
    global _model, _model_error, _model_failed_at
    with _model_lock:
        if _model_error is not None:
            if _clock() - _model_failed_at < RETRY_AFTER:
                raise _model_error
            _model_error = None
        if _model is None:
            try:
                from fastembed import TextEmbedding

                model = TextEmbedding(EMBEDDING_MODEL)
            except Exception as exc:
                _model_error = EmbeddingUnavailable(f"could not load {EMBEDDING_MODEL}: {exc!r}")
                _model_error.__cause__ = exc
                _model_failed_at = _clock()
                raise _model_error

            def embed(texts: list[str]) -> list[list[float]]:
                try:
                    return [vector.tolist() for vector in model.embed(texts)]
                except Exception as exc:
                    raise EmbeddingUnavailable(repr(exc)) from exc

            _model = embed
        return _model
