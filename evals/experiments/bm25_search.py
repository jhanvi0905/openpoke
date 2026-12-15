"""The 5 agents used last, a BM25 search tool for the rest, and the stricter rule. Rejected: see ADR 1."""

from html import escape

from evals.experiments import Experiment, Tool
from evals.experiments.stricter_rule import RULE
from server.services.execution import AgentCard, search_cards, shortlist_agents

SEARCH_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_agents",
        "description": (
            "Search all existing agents, including older ones not shown in <active_agents>. Read-only. Call it only "
            "when a request points back to earlier work. Write a short keyword query and include synonyms. Returns "
            "up to 5 agent cards."
        ),
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Keywords and synonyms for the earlier task."}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}


def render(card: AgentCard) -> str:
    name, purpose, status = (escape(text, quote=True) for text in (card.name, card.purpose, card.status))
    return f'<agent name="{name}" purpose="{purpose}" status="{status}" />'


def newest_agents() -> str:
    newest_first, hidden, _ = shortlist_agents("")  # an empty message matches nothing, which leaves the agents used last
    shown = [render(card) for card in reversed(newest_first)]
    return "\n".join([*shown, f"{hidden} older agents are not shown. Use search_agents to find them."])


def search(arguments: dict) -> tuple[str, list[str]]:
    cards, _ = search_cards(str(arguments.get("query") or ""))
    return "\n".join(map(render, cards)) or "No matching agents.", [card.name for card in cards]


EXPERIMENT = Experiment(
    rule=RULE + " If you are unsure whether older work exists, call search_agents before creating.",
    agent_list=newest_agents,
    tools=(Tool(SEARCH_SCHEMA, search),),
)
