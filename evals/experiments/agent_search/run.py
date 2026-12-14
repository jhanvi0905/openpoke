"""Experiment 1: the router finds agents with BM25 search instead of reading the full list. Not shipped.

    python -m evals.experiments.agent_search.run --arm search --out /tmp/search.csv

Arms: `search` shows the 5 most recent agents, adds a BM25 search_agents tool and uses the stricter
reuse rule. `rule` keeps the full list and only changes the rule. `same-item` does the same with the
rule from spec #6.
To run an errored request again, name its size, repeat and ID, with the same --out: the new row is added.
    ... --arm same-item --sizes 1000 --seeds 2 --ids Q07 --out results_same_item.csv
Makes live model calls. No agent runs and app data is untouched. Langfuse is off.
"""

import argparse
import asyncio
import csv
import json
import math
import os
import re
import time
from collections import Counter
from html import escape
from pathlib import Path

os.environ.update(LANGFUSE_PUBLIC_KEY="", LANGFUSE_SECRET_KEY="")  # before server loads

from evals import run_t5 as t5  # noqa: E402
from evals.roster_gen import QUERIES, make_world  # noqa: E402
from server.agents.interaction_agent.agent import build_system_prompt, prepare_message_with_history  # noqa: E402
from server.agents.interaction_agent.tools import get_tool_schemas  # noqa: E402
from server.openrouter_client import OpenRouterError, request_chat_completion  # noqa: E402
from server.services.execution.log_store import ExecutionAgentLogStore, agent_slug  # noqa: E402

RECENT = 5
TOP_K = 5
MAX_CALLS = 8  # the baseline allows 3; a search needs a turn of its own

REPLACED_LINE = "Don't worry if the agent name is unrelated"
RULE = (
    "Reuse an agent only when the request continues the exact task on its card: the same object (the same email "
    "thread, booking, reminder or search) **and** the same job on it. The same person is not enough, and the same "
    "person plus a shared topic word is still not enough. For example, if an agent is replying to Sam's \"Contract "
    "renewal\" email, then \"Sam wants a call about pricing\" is a new task and gets a new agent."
)
# Spec #6. Gets one paid run; do not reword it after that.
SAME_ITEM_RULE = (
    "When using `send_message_to_agent`, reuse an existing agent when the request is about the same item that agent "
    "worked on (the same email thread, booking, reminder or search), even if the user now wants something different "
    "done with it. Pass the request on by using that agent's exact `agent_name`. Sharing only a person or a topic "
    "word is not enough: that is a new task and gets a new agent."
)
SEARCH_HINT = " If you are unsure whether older work exists, call search_agents before creating."
RULES = {"search": RULE + SEARCH_HINT, "rule": RULE, "same-item": SAME_ITEM_RULE}
SEARCH_TOOL = {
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


def system_prompt(arm: str) -> str:
    """Today's prompt with its one reuse line replaced."""
    lines = build_system_prompt().split("\n")
    [index] = [i for i, line in enumerate(lines) if REPLACED_LINE in line]
    lines[index] = "- IMPORTANT: " + RULES[arm]
    return "\n".join(lines)


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def first_sentence(text: str, limit: int = 20) -> str:
    return " ".join(re.split(r"(?<=[.!?])\s", text.strip())[0].split()[:limit])


class AgentIndex:
    """BM25 over name, purpose and status: rank_bm25's BM25Okapi formula (k1 1.5, b 0.75, epsilon 0.25)."""

    def __init__(self, cards: dict[str, dict]):
        self.names = list(cards)
        self.docs = [Counter(words(" ".join(card.values()) + " " + name)) for name, card in cards.items()]
        self.lengths = [sum(doc.values()) for doc in self.docs]
        self.average = sum(self.lengths) / len(self.lengths)
        containing = Counter(word for doc in self.docs for word in doc)
        idf = {w: math.log(len(self.docs) - f + 0.5) - math.log(f + 0.5) for w, f in containing.items()}
        floor = 0.25 * sum(idf.values()) / len(idf)
        self.idf = {word: value if value >= 0 else floor for word, value in idf.items()}

    def search(self, query: str) -> list[str]:
        scores = [
            sum(self.idf.get(w, 0) * doc[w] * 2.5 / (doc[w] + 1.5 * (0.25 + 0.75 * length / self.average))
                for w in words(query) if w in doc)
            for doc, length in zip(self.docs, self.lengths)
        ]
        best = sorted(range(len(scores)), key=lambda i: -scores[i])[:TOP_K]
        return [self.names[i] for i in best if scores[i] > 0]


def load_world(size: int, seed: int) -> tuple[list[str], dict[str, dict]]:
    folder = Path(t5.WORK_DIR) / f"{size}-{seed}"
    names = make_world(size, folder, seed=seed)
    logs = ExecutionAgentLogStore(folder / "execution_agents")
    cards = {}
    for name in names:
        entries = list(logs.iter_entries(name))
        requests = [payload for tag, _, payload in entries if tag == "agent_request"]
        replies = [payload for tag, _, payload in entries if tag == "agent_response"]
        cards[name] = {"purpose": first_sentence(requests[0]), "status": first_sentence(replies[-1]) if replies else ""}
    return names, cards


def render_card(name: str, card: dict) -> str:
    name, purpose, status = (escape(text, quote=True) for text in (name, card["purpose"], card["status"]))
    return f'<agent name="{name}" purpose="{purpose}" status="{status}" />'


def render_list(arm: str, names: list[str], cards: dict[str, dict]) -> str:
    if arm != "search":
        return "\n".join(f'<agent name="{escape(name, quote=True)}" />' for name in names)
    shown = [render_card(name, cards[name]) for name in names[-RECENT:]]
    return "\n".join([*shown, f"{len(names) - RECENT} older agents are not shown. Use search_agents to find them."])


async def ask(messages: list, arm: str, cache_key: str) -> dict:
    tools = get_tool_schemas() + ([SEARCH_TOOL] if arm == "search" else [])
    for attempt in range(t5.ATTEMPTS):
        try:
            response = await request_chat_completion(
                model=t5.MODEL, messages=messages, system=system_prompt(arm), tools=tools,
                temperature=0, observation_name="experiment", prompt_cache_key=cache_key,
            )
            if (response.get("choices") or [{}])[0].get("message"):
                return response
            error = OpenRouterError(str(response.get("error")))
        except OpenRouterError as exc:
            error = exc
        await asyncio.sleep(5 * 2**attempt)
    raise error


async def route(query: dict, arm: str, size: int, seed: int, names: list, cards: dict, index: AgentIndex,
                gate: asyncio.Semaphore) -> dict:
    """Run one query until the router's first dispatch."""
    messages = prepare_message_with_history(query["text"], "", active_agents=render_list(arm, names, cards))
    seen = set(names[-RECENT:] if arm == "search" else names)
    row = {"arm": arm, "agents": size, "repeat": seed, "id": query["id"], "kind": query["kind"],
           "owner": query["owner"] or "", "chosen": "", "outcome": "error", "all_dispatched": "", "searches": "",
           "owner_found": "", "chosen_was_seen": "", "calls": 0, "first_input_tokens": 0, "input_tokens": 0,
           "output_tokens": 0, "seconds": 0, "reply": "", "error": ""}
    searches, found, dispatched = [], [], []
    async with gate:
        started = time.time()
        try:
            while row["calls"] < MAX_CALLS and not dispatched:
                response = await ask(messages, arm, f"experiment-{arm}-{size}-{seed}")
                usage = response.get("usage") or {}
                row["calls"] += 1
                row["first_input_tokens"] = row["first_input_tokens"] or usage.get("prompt_tokens", 0)
                row["input_tokens"] += usage.get("prompt_tokens", 0)
                row["output_tokens"] += usage.get("completion_tokens", 0)
                message = response["choices"][0]["message"]
                calls = message.get("tool_calls") or []
                dispatched = t5.dispatched(calls)
                if not calls:
                    row["reply"] = (message.get("content") or "")[:200]
                    break
                messages.append({"role": "assistant", "content": message.get("content") or "", "tool_calls": calls})
                for call in calls:
                    result = '{"status": "delivered"}'
                    if call["function"]["name"] == "send_message_to_user":
                        row["reply"] = call["function"]["arguments"][:200]
                    if call["function"]["name"] == "search_agents":
                        text = json.loads(call["function"]["arguments"]).get("query", "")
                        hits = index.search(text)
                        searches.append(text)
                        found += hits
                        seen |= set(hits)
                        result = "\n".join(render_card(name, cards[name]) for name in hits) or "No matching agents."
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
            row.update(
                outcome=t5.score(query, dispatched, {agent_slug(name) for name in names}),
                chosen=dispatched[0] if dispatched else "", all_dispatched=" | ".join(dispatched),
                searches=" || ".join(searches),
                owner_found=(query["owner"] in found) if query["owner"] and searches else "",
                chosen_was_seen=(dispatched[0] in seen) if dispatched else "",
            )
        except Exception as exc:  # keep the other rows; an error is reported, never scored
            row["error"] = f"{type(exc).__name__}: {exc}"[:200]
        row["seconds"] = round(time.time() - started, 1)
    return row


def save(row: dict, out: Path) -> None:
    """Add one routed request to the file. Never overwrites: rows are paid for, and their count is the spend."""
    with open(out, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if out.stat().st_size == 0:
            writer.writeheader()
        writer.writerow(row)


async def main(args: argparse.Namespace) -> None:
    queries = [query for query in QUERIES["queries"] if not args.ids or query["id"] in args.ids]
    args.out.touch()  # a bad path must fail before any paid request
    gate = asyncio.Semaphore(t5.PARALLEL)

    async def route_and_save(*request) -> dict:
        row = await route(*request, gate)
        save(row, args.out)  # at once, so a stopped run keeps what it paid for
        return row

    for size in args.sizes:
        for seed in args.seeds:
            names, cards = load_world(size, seed)
            index = AgentIndex(cards)
            results = await asyncio.gather(*(
                route_and_save(query, args.arm, size, seed, names, cards, index) for query in queries))
            print(args.arm, size, seed, dict(Counter(row["outcome"] for row in results)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=list(RULES), required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 1000])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--ids", nargs="+", help="only these query IDs")
    parser.add_argument("--out", type=Path, required=True, help="CSV to add rows to")
    asyncio.run(main(parser.parse_args()))
