"""explicit_choice: embedding_search, plus an explicit choice with similar past routing decisions as examples.

The router must name one listed agent, or choose NEW and say why in one line. Before the request it sees 3 past
routing decisions most similar to it, at least one reuse and one NEW, taken from the requests already routed
(their labelled rows are in evals/results). Issue #29.

Result, on the fresh requests: scored the same as embedding_search (1 wrong of 74), but it named 5 of its 16 new
agents literally "NEW", which the app would reuse. Not adopted: see ADR 4. Do not reuse the rule as it is: it never
says a new agent needs its own name.

Evidence: picking one candidate or none beats judging each pair (ComEM, about +17 F1); similar past examples
raised tool-choice accuracy by 18 to 36 points (Anthropic; LangChain).
"""

from html import escape

import yaml

from evals.experiments import Experiment
from evals.roster_gen import REQUESTS_DIR
from server.services.execution import agent_search

FAULTY = {"U11", "U17", "Q19"}  # labels ADR 3 found faulty or unclear
PAST = [(stem, query) for stem in ("routing_queries", "unseen_requests", "held_out_queries")
        for query in yaml.safe_load((REQUESTS_DIR / f"{stem}.yaml").read_text(encoding="utf-8"))["queries"]
        if query["id"] not in FAULTY]
SHOWN = 3

RULE = (
    "When using `send_message_to_agent`, choose exactly one: an agent listed in <active_agents> or found by "
    "search_agents, by its exact `agent_name`, when the request continues that agent's work; or NEW, a new agent. "
    "If you choose NEW, first write one line, `NEW: <why no listed agent fits>`. <past_routing_decisions> shows "
    "how similar requests were routed before."
)


def render(query: dict) -> str:
    request = escape(query["text"], quote=True)
    if query["owner"]:
        return f'<decision request="{request}" choice="{escape(query["owner"], quote=True)}" />'
    reason = (f'a new item, not the one "{query["looks_like"]}" handled' if query.get("looks_like")
              else "no earlier agent did this task")
    return f'<decision request="{request}" choice="NEW" reason="{escape(reason, quote=True)}" />'


def past_decisions(text: str) -> str:
    """The most similar past decisions, most similar first, with at least one reuse and one NEW."""
    past = [query for _, query in PAST if query["text"] != text]
    [vector, *vectors] = agent_search._model_embedder()([text, *(query["text"] for query in past)])
    ranked = [past[i] for i in sorted(range(len(past)), key=lambda i: -agent_search._cosine(vector, vectors[i]))]
    reuse = next(query for query in ranked if query["owner"])
    new = next(query for query in ranked if not query["owner"])
    rest = [query for query in ranked if query not in (reuse, new)][: SHOWN - 2]
    shown = sorted([reuse, new, *rest], key=ranked.index)
    return "\n".join(["<past_routing_decisions>", *map(render, shown), "</past_routing_decisions>"])


EXPERIMENT = Experiment(
    rule=RULE,
    settings={"router_roster": "shortlist", "router_search": "embedding"},
    examples=past_decisions,
)
