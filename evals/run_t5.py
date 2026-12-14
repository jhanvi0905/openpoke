"""T5: ask the real router model which agent gets each query, and score its choice.

    python -m evals.run_t5 --arm shortlist --roster shortlist

No agent runs and app data is untouched: every roster is synthetic and temporary.
The app's prompt makes the router greet the user before it calls an agent, so a reply
without a dispatch gets a "delivered" tool result and another turn, up to MAX_CALLS.
With the short list, search_agents really runs, and a request gets as many turns as in the app.

Rows are added to the --out file, never overwritten. To run an errored request again, name
its size, repeat and ID, with the same --arm, --roster and --out:
    ... --arm shortlist --roster shortlist --sizes 1000 --seeds 2 --ids Q07
"""

import argparse
import asyncio
import csv
import json
import os
import re
import tempfile
from collections import defaultdict
from html import unescape
from pathlib import Path

import yaml

MODEL = "muse-spark-1.3"  # pinned, so every arm uses the same router
WORK_DIR = tempfile.mkdtemp(prefix="openpoke-t5-")
os.environ.update(OPENPOKE_DATA_DIR=WORK_DIR, OPENROUTER_BASE_URL="https://api.meta.ai/v1")  # before server loads

from evals.roster_gen import EVALS_DIR, QUERIES, make_world  # noqa: E402
from server.agents.interaction_agent.agent import build_system_prompt, prepare_message_with_history  # noqa: E402
from server.agents.interaction_agent.runtime import InteractionAgentRuntime  # noqa: E402
from server.agents.interaction_agent.tools import (  # noqa: E402
    ToolResult, chosen_agent_seen, describe_search, format_tool_result, get_tool_schemas, handle_tool_call,
    parse_tool_arguments, search_is_offered,
)
from server.config import get_settings  # noqa: E402
from server.observability import (  # noqa: E402
    estimate_tokens, flush_tracing, get_langfuse, new_trace, traced_observation, tracing_only,
)
from server.openrouter_client import OpenRouterError, request_chat_completion  # noqa: E402
from server.services.execution import log_store, roster  # noqa: E402
from server.services.execution.log_store import agent_slug  # noqa: E402

MAX_CALLS = 3  # full list: the limit the baseline was recorded with
ATTEMPTS = 4
PARALLEL = 4
COLUMNS = [
    "arm", "model", "roster", "queries", "agents", "repeat", "id", "kind", "owner", "chosen", "outcome",
    "all_dispatched", "searches", "owner_listed", "owner_found", "calls", "agents_listed", "list_chars",
    "prompt_tokens", "cached_tokens", "model_returned", "error",
]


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


def run_search(call: dict) -> tuple[dict, str]:
    """Run the app's search tool: the query with what it found, and what the app would tell the router."""
    arguments, error = parse_tool_arguments(call["function"].get("arguments"))
    result = (ToolResult(success=False, payload={"error": error}) if error
              else handle_tool_call("search_agents", arguments, call["id"]))
    search = {"query": str(arguments.get("query") or "(no query)"), **describe_search(result)}
    return search, format_tool_result("search_agents", arguments, result)


def describe_dispatches(names: list[str], known: set[str], listed: list[str], found: list[str]) -> list[dict]:
    """Each choice in the app's trace fields. ``listed`` and ``found`` are what the router had seen by then."""
    dispatches, created = [], []
    for name in filter(None, names):  # the app rejects a call without a name
        is_new = agent_slug(name) not in known | {agent_slug(new) for new in created}
        seen = chosen_agent_seen(name, is_new, listed=listed, found=found, created=created)
        if is_new:
            created.append(name)
        dispatches.append({"requested_name": name, "decision": "create" if is_new else "reuse",
                           "chosen_agent_seen": seen})
    return dispatches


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
        with tracing_only():
            get_langfuse().create_score(name=name, value=float(value), data_type="NUMERIC", trace_id=trace_id)


async def route(query: dict, messages: list, n: int, cache_key: str, known: set[str], gate: asyncio.Semaphore) -> dict:
    """Run one query, as one trace, until the router's first dispatch."""
    listed = re.search(r"<active_agents>\n(.*?)\n</active_agents>", messages[0]["content"], re.S).group(1)
    listed_names = [unescape(name) for name in re.findall(r'<agent name="([^"]*)"', listed)]
    listed_slugs = {agent_slug(name) for name in listed_names}
    owner = query["owner"] and agent_slug(query["owner"])
    row = {"id": query["id"], "kind": query["kind"], "owner": query["owner"] or "", "chosen": "", "outcome": "error",
           "all_dispatched": "", "searches": "", "owner_listed": owner in listed_slugs if owner else "",
           "owner_found": "", "calls": 0, "agents_listed": listed.count("<agent "), "list_chars": len(listed),
           "prompt_tokens": "", "cached_tokens": "", "model_returned": "", "error": ""}
    can_search = search_is_offered()
    # Stopping a router that is still searching would hide the duplicate it was about to create.
    max_calls = InteractionAgentRuntime.MAX_TOOL_ITERATIONS if can_search else MAX_CALLS
    messages, names, searches, found, dispatches = list(messages), [], [], [], []
    async with gate:
        try:
            mode = get_settings().router_roster
            tags = ("t5", f"arm:{get_settings().variant}", f"roster:{mode}", f"world:{n}", f"kind:{query['kind']}")
            # The query is synthetic, so its text is sent even when content capture is off.
            with (new_trace("t5-routing", *tags, metadata={"step_id": query["id"]}),
                  traced_observation("t5.routing", input=query["text"]) as routing):
                with tracing_only():
                    routing.update(metadata={
                        "router_roster": mode, "roster_size": len(known), "roster_names_shown": listed_names,
                        "roster_tokens_est": estimate_tokens(listed)})
                while row["calls"] < max_calls and not names:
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
                    with tracing_only():  # before this reply's own searches run: it was written without them
                        dispatches = describe_dispatches(names, known, listed_names, found)
                    if not calls:
                        break
                    messages.append({"role": "assistant", "content": message.get("content") or "", "tool_calls": calls})
                    for call in calls:
                        result = '{"status": "delivered"}'
                        if can_search and call["function"]["name"] == "search_agents":
                            search, result = run_search(call)
                            searches.append(search)
                            found += search["agents_found"]
                        messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
                row.update(outcome=score(query, names, known), chosen=names[0] if names else "",
                           all_dispatched=" | ".join(names), searches=" || ".join(search["query"] for search in searches),
                           owner_found=owner in map(agent_slug, found) if owner and searches else "")
                with tracing_only():
                    # The first choice, the one that is scored, also goes at the top, where charts can filter on it.
                    first = dispatches[0] if dispatches and names[0] else {}
                    routing.update(metadata={
                        "search_count": len(searches), "searches": searches, "dispatches": dispatches, **first})
                send_scores(routing, row)
        except Exception as exc:  # keep the other rows; an error is reported, never scored
            row["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return row


def load(out: Path) -> list[dict]:
    with open(out, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def check_owners(queries: list[dict]) -> None:
    """A misspelt owner would make right answers score as wrong, so it must fail before any paid request."""
    known = {agent_slug(owner["name"]) for owner in QUERIES["owner_agents"]}
    unknown = [query["id"] for query in queries if query["owner"] and agent_slug(query["owner"]) not in known]
    if unknown:
        raise SystemExit(f"No agent in the worlds owns {', '.join(unknown)}. Check the owner names.")


def prepare_file(out: Path) -> None:
    """A bad path, or a file this version cannot add rows to, must fail before any paid request."""
    out.touch()
    with open(out, newline="", encoding="utf-8") as handle:
        header = next(csv.reader(handle), None)
    if header and header != COLUMNS:
        raise SystemExit(f"{out} has other columns, so it is from another version of T5. Choose another --out.")


def save(row: dict, out: Path) -> None:
    """Add one routed request to the file. Never overwrites: rows are paid for, and their count is the spend."""
    with open(out, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        if out.stat().st_size == 0:
            writer.writeheader()
        writer.writerow(row)


async def main(args: argparse.Namespace) -> None:
    get_settings().variant = args.arm
    if getattr(args, "roster", None):
        get_settings().router_roster = args.roster
    path = getattr(args, "queries", None) or EVALS_DIR / "routing_queries.yaml"
    queries = [q for q in yaml.safe_load(path.read_text(encoding="utf-8"))["queries"]
               if not args.ids or q["id"] in args.ids]
    check_owners(queries)
    run = {"arm": args.arm, "model": MODEL, "roster": get_settings().router_roster, "queries": path.stem}
    prepare_file(args.out)
    gate = asyncio.Semaphore(PARALLEL)

    async def route_and_save(query: dict, prompt: list, n: int, repeat: int, known: set[str]) -> dict:
        row = await route(query, prompt, n, f"t5-{args.arm}-{n}-{repeat}", known, gate)
        save({**run, "agents": n, "repeat": repeat, **row}, args.out)  # at once, so a stopped run keeps it
        return row

    for n in args.sizes:
        for repeat in getattr(args, "seeds", None) or range(1, args.repeats + 1):
            # Each repeat is a different world, and every arm gets the same ones.
            get_settings().repeat = get_settings().seed = str(repeat)
            world = Path(WORK_DIR) / f"{n}-{repeat}"
            known = {agent_slug(name) for name in make_world(n, world, seed=repeat)}
            roster._agent_roster = roster.AgentRoster(world / "execution_agents" / "roster.json")
            log_store._execution_agent_logs = log_store.ExecutionAgentLogStore(world / "execution_agents")
            prompts = [prepare_message_with_history(query["text"], "") for query in queries]
            results = await asyncio.gather(*(
                route_and_save(query, prompt, n, repeat, known) for query, prompt in zip(queries, prompts)
            ))
            print(f"{n} agents, repeat {repeat}: {sum(r['outcome'] == 'correct' for r in results)}/{len(results)}")
    flush_tracing()
    summarise([row for row in load(args.out) if all(row[key] == value for key, value in run.items())])


def final(rows: list[dict]) -> list[dict]:
    """One row per request: its first answer, or its error if it never got one."""
    kept = {}
    for row in rows:
        key = row["agents"], row["repeat"], row["id"]
        if key not in kept or kept[key]["outcome"] == "error":
            kept[key] = row
    return list(kept.values())


def summarise(rows: list[dict]) -> None:
    """Print the totals of one version, including requests routed by earlier runs into the same file."""
    groups = defaultdict(list)
    for row in final(rows):
        for kind in ("all", row["kind"]):
            groups[int(row["agents"]), kind].append(row)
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
    parser.add_argument("--roster", choices=["full", "shortlist"], help="default: the app's ROUTER_ROSTER setting")
    parser.add_argument("--repeats", type=int, default=3, help="run repeats 1 to this number")
    parser.add_argument("--seeds", type=int, nargs="+", help="run only these repeats, e.g. 2")
    parser.add_argument("--ids", nargs="+", help="only these query IDs")
    parser.add_argument("--queries", type=Path, help="YAML file to take `queries:` from; the worlds stay the same")
    parser.add_argument("--out", type=Path)
    options = parser.parse_args()
    options.out = options.out or EVALS_DIR / "results" / f"t5_{options.arm}.csv"
    asyncio.run(main(options))
