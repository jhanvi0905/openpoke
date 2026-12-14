"""T5: ask the real router model which agent gets each query, and score its choice.

    python -m evals.run_t5 --arm baseline

No agent runs and app data is untouched: every roster is synthetic and temporary.
The app's prompt makes the router greet the user before it calls an agent, so a reply
without a dispatch gets a "delivered" tool result and another turn, up to MAX_CALLS.
"""

import argparse
import asyncio
import csv
import json
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path

MODEL = "muse-spark-1.3"  # pinned, so every arm uses the same router
WORK_DIR = tempfile.mkdtemp(prefix="openpoke-t5-")
os.environ.update(OPENPOKE_DATA_DIR=WORK_DIR, OPENROUTER_BASE_URL="https://api.meta.ai/v1")  # before server loads

from evals.roster_gen import EVALS_DIR, QUERIES, make_world  # noqa: E402
from server.agents.interaction_agent.agent import build_system_prompt, prepare_message_with_history  # noqa: E402
from server.agents.interaction_agent.tools import get_tool_schemas  # noqa: E402
from server.config import get_settings  # noqa: E402
from server.observability import flush_tracing, get_langfuse, new_trace, traced_observation  # noqa: E402
from server.openrouter_client import OpenRouterError, request_chat_completion  # noqa: E402
from server.services.execution import log_store, roster  # noqa: E402
from server.services.execution.log_store import agent_slug  # noqa: E402

MAX_CALLS = 3
ATTEMPTS = 4
PARALLEL = 4


async def ask(messages: list, cache_key: str) -> dict:
    for attempt in range(ATTEMPTS):
        try:
            response = await request_chat_completion(
                model=MODEL, messages=messages, system=build_system_prompt(), tools=get_tool_schemas(),
                temperature=0, observation_name="llm.interaction", prompt_cache_key=cache_key,
            )
            if (response.get("choices") or [{}])[0].get("message"):
                return response
            error = OpenRouterError(f"no message in response: {response.get('error')}")
        except OpenRouterError as exc:
            error = exc
        await asyncio.sleep(5 * 2**attempt)
    raise error


def dispatched(calls: list) -> list[str]:
    """Agent names in the order the router messaged them."""
    names = []
    for call in calls:
        if call["function"]["name"] == "send_message_to_agent":
            try:
                names.append(str(json.loads(call["function"]["arguments"])["agent_name"]))
            except (ValueError, KeyError, TypeError):
                names.append("")  # malformed call: scored as wrong
    return names


def score(query: dict, names: list[str], known: set[str]) -> str:
    if not names:
        return "no_dispatch"
    if not names[0]:
        return "malformed"
    slug = agent_slug(names[0])
    if query["owner"] is None:
        return "correct" if slug not in known else "wrong_agent"
    if slug == agent_slug(query["owner"]):
        return "correct"
    return "wrong_agent" if slug in known else "duplicate"


def send_scores(routing, row: dict) -> None:
    """Put the verdict on the trace, so charts can average it and a failure explains itself."""
    verdict = {"should_pick": row["owner"] or "a new agent", "picked": row["chosen"], "outcome": row["outcome"]}
    routing.update(output=verdict)
    trace_id = getattr(routing, "trace_id", None)  # absent when Langfuse could not start
    for name, value in {
        "routing_correct": row["outcome"] == "correct",
        "duplicate_agent": row["outcome"] == "duplicate",
        "active_agents_count": row["agents_listed"],
    }.items():
        get_langfuse().create_score(name=name, value=float(value), data_type="NUMERIC", trace_id=trace_id)


async def route(query: dict, messages: list, n: int, cache_key: str, known: set[str], gate: asyncio.Semaphore) -> dict:
    """Run one query, as one trace, until the router's first dispatch."""
    listed = re.search(r"<active_agents>\n(.*?)\n</active_agents>", messages[0]["content"], re.S).group(1)
    row = {"id": query["id"], "kind": query["kind"], "owner": query["owner"] or "", "chosen": "", "outcome": "error",
           "all_dispatched": "", "calls": 0, "agents_listed": listed.count("<agent "), "list_chars": len(listed),
           "prompt_tokens": "", "cached_tokens": "", "model_returned": "", "error": ""}
    messages, names = list(messages), []
    async with gate:
        try:
            tags = ("t5", f"arm:{get_settings().variant}", f"world:{n}", f"kind:{query['kind']}")
            # The query is synthetic, so its text is sent even when content capture is off.
            with (new_trace("t5-routing", *tags, metadata={"step_id": query["id"]}),
                  traced_observation("t5.routing", input=query["text"]) as routing):
                while row["calls"] < MAX_CALLS and not names:
                    response = await ask(messages, cache_key)
                    row["calls"] += 1
                    if row["calls"] == 1:  # later calls only add the greeting
                        usage = response.get("usage") or {}
                        row["prompt_tokens"] = usage.get("prompt_tokens", "")
                        row["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", "")
                        row["model_returned"] = response.get("model", "")
                    message = response["choices"][0]["message"]
                    calls = message.get("tool_calls") or []
                    names = dispatched(calls)
                    if not calls:
                        break
                    messages.append({"role": "assistant", "content": message.get("content") or "", "tool_calls": calls})
                    messages += [{"role": "tool", "tool_call_id": call["id"], "content": '{"status": "delivered"}'}
                                 for call in calls]
                row.update(outcome=score(query, names, known), chosen=names[0] if names else "",
                           all_dispatched=" | ".join(names))
                send_scores(routing, row)
        except Exception as exc:  # keep the other rows; an error is reported, never scored
            row["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return row


async def main(args: argparse.Namespace) -> None:
    get_settings().variant = args.arm
    queries = [q for q in QUERIES["queries"] if not args.ids or q["id"] in args.ids]
    rows, gate = [], asyncio.Semaphore(PARALLEL)
    for n in args.sizes:
        for repeat in range(1, args.repeats + 1):
            # Each repeat is a different world, and every arm gets the same ones.
            get_settings().repeat = get_settings().seed = str(repeat)
            world = Path(WORK_DIR) / f"{n}-{repeat}"
            known = {agent_slug(name) for name in make_world(n, world, seed=repeat)}
            roster._agent_roster = roster.AgentRoster(world / "execution_agents" / "roster.json")
            log_store._execution_agent_logs = log_store.ExecutionAgentLogStore(world / "execution_agents")
            prompts = [prepare_message_with_history(query["text"], "") for query in queries]
            results = await asyncio.gather(*(
                route(query, prompt, n, f"t5-{args.arm}-{n}-{repeat}", known, gate)
                for query, prompt in zip(queries, prompts)
            ))
            rows += [{"arm": args.arm, "model": MODEL, "agents": n, "repeat": repeat, **row} for row in results]
            print(f"{n} agents, repeat {repeat}: {sum(r['outcome'] == 'correct' for r in results)}/{len(results)}")
            with open(args.out, "w", newline="", encoding="utf-8") as handle:  # saved as it goes
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    flush_tracing()
    summarise(rows)


def summarise(rows: list[dict]) -> None:
    groups = defaultdict(list)
    for row in rows:
        for kind in ("all", row["kind"]):
            groups[row["agents"], kind].append(row)
    for (n, kind), group in sorted(groups.items()):
        scored = [row for row in group if row["outcome"] != "error"]
        owned = [row for row in scored if row["owner"]]
        share = lambda part, whole: f"{len(part) / len(whole):.0%}" if whole else "n/a"  # noqa: E731
        print(f"{n:>5} {kind:<11} accuracy {share([r for r in scored if r['outcome'] == 'correct'], scored):>4}"
              f"  duplicates {share([r for r in owned if r['outcome'] == 'duplicate'], owned):>4}"
              f"  scored {len(scored)}/{len(group)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", required=True, help="label for this version, e.g. baseline")
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 1000])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--ids", nargs="+", help="only these query IDs")
    parser.add_argument("--out", type=Path)
    options = parser.parse_args()
    options.out = options.out or EVALS_DIR / "results" / f"t5_{options.arm}.csv"
    asyncio.run(main(options))
