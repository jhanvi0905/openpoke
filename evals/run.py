"""Ask the real router model which agent gets each request, and score its choice.

    python -m evals.run <experiment> --practice             # scripted router: free, saves nothing
    python -m evals.run <experiment> --max-requests 144     # real router: paid
    python -m evals.report                                  # every experiment against the targets

Experiments are the files in evals/experiments. Everything else is the same for all of them: the
model, requests, agent sizes, repeats, call limit, scoring and tracing.
No agent runs and app data is untouched: every roster is synthetic and temporary.
The app's prompt makes the router greet the user before it calls an agent, so a reply without a
dispatch gets a "delivered" tool result and another turn, up to the app's own limit.

Rows are added to evals/results/<experiment>.csv, never overwritten. --max-requests counts the rows
already there. To run an errored request again, name its size, repeat and ID:
    python -m evals.run short_list --sizes 1000 --repeats 2 --ids Q07 --max-requests 157
"""

import argparse
import asyncio
import hashlib
import inspect
import json
import os
import re
import sys
import tempfile
import time
from html import unescape
from pathlib import Path

import yaml

# Pinned, so every experiment uses the same router. Another provider: set all three, e.g. EVAL_MODEL=claude-sonnet-5-5
# EVAL_BASE_URL=https://api.anthropic.com/v1 EVAL_TEMPERATURE=default (that model rejects any other temperature).
MODEL = os.getenv("EVAL_MODEL") or "muse-spark-1.3"
BASE_URL = os.getenv("EVAL_BASE_URL") or "https://api.meta.ai/v1"
_TEMPERATURE = os.getenv("EVAL_TEMPERATURE") or "0"  # parsed as JSON, so the default stays the integer 0 the results were made with
TEMPERATURE = None if _TEMPERATURE == "default" else json.loads(_TEMPERATURE)
WORK_DIR = tempfile.mkdtemp(prefix="openpoke-evals-")
os.environ.update(OPENPOKE_DATA_DIR=WORK_DIR, OPENROUTER_BASE_URL=BASE_URL)  # before server loads

from evals import experiments, manifest, report, results_file  # noqa: E402
from evals.roster_gen import EVALS_DIR, GATES, QUERIES, QUERIES_PATH, make_world  # noqa: E402
from server import observability  # noqa: E402
from server.agents.interaction_agent.agent import (  # noqa: E402
    build_system_prompt, prepare_message_with_history, render_active_agents)
from server.agents.interaction_agent.runtime import InteractionAgentRuntime  # noqa: E402
from server.agents.interaction_agent.tools import (  # noqa: E402
    ToolResult, chosen_agent_seen, describe_search, format_tool_result, get_tool_schemas, handle_tool_call,
    parse_tool_arguments, search_is_offered,
)
from server.config import get_settings  # noqa: E402
from server.observability import (  # noqa: E402
    estimate_tokens, flush_tracing, get_langfuse, new_trace, prompt_version, traced_observation, tracing_only,
)
from server.openrouter_client import OpenRouterError, request_chat_completion  # noqa: E402
from server.services.execution import agent_search, log_store, roster  # noqa: E402
from server.services.execution.log_store import agent_slug  # noqa: E402

LIVE = GATES["live"]
MAX_CALLS = InteractionAgentRuntime.MAX_TOOL_ITERATIONS
ATTEMPTS = 4
PARALLEL = 4
APP_DEFAULTS = {"router_roster": "full", "router_search": "bm25"}  # whatever .env says, an experiment starts from the app before ADR 3, so `baseline` keeps its meaning
REUSE_LINE = "Don't worry if the agent name is unrelated"  # part of the prompt line that a rule replaces


def request_config(experiment: experiments.Experiment) -> tuple[str, list]:
    """The system prompt and tools every request of the run is sent. Call it once the experiment's settings apply."""
    return system_prompt(experiment), [*get_tool_schemas(), *(tool.schema for tool in experiment.tools)]


def system_prompt(experiment: experiments.Experiment) -> str:
    if not experiment.rule:
        return build_system_prompt()
    lines = build_system_prompt().split("\n")
    [index] = [i for i, line in enumerate(lines) if REUSE_LINE in line]
    lines[index] = "- IMPORTANT: " + experiment.rule
    return "\n".join(lines)


def first_message(experiment: experiments.Experiment, text: str, listing: str) -> list:
    """The router's first message: the app's, with the experiment's examples before the request."""
    [message] = prepare_message_with_history(text, "", active_agents=listing)
    if experiment.examples:
        before, turn, request = message["content"].rpartition("\n\n<new_user_message>")
        if not turn:  # the app's message changed shape: fail, rather than put the examples in the wrong place
            raise ValueError("The router's message has no <new_user_message>, so the examples have nowhere to go.")
        message = {**message, "content": f"{before}\n\n{experiment.examples(text)}{turn}{request}"}
    return [message]


async def ask(messages: list, system: str, tools: list, cache_key: str) -> dict:
    for attempt in range(ATTEMPTS):
        try:
            response = await request_chat_completion(
                model=MODEL, messages=messages, system=system, tools=tools,
                temperature=TEMPERATURE, observation_name="llm.interaction", prompt_cache_key=cache_key,
            )
            if (response.get("choices") or [{}])[0].get("message"):
                return response
            error = OpenRouterError(f"no message in response: {response.get('error')}")
        except OpenRouterError as exc:
            error = exc
        await asyncio.sleep(5 * 2**attempt)
    raise error


def practise(query: dict, messages: list, tools: list) -> dict:
    """A scripted router that greets, searches if it can, then makes the right choice."""
    steps = [("send_message_to_user", {"message": "On it."})]
    if any(tool["function"]["name"] == "search_agents" for tool in tools):
        steps.append(("search_agents", {"query": query["text"]}))
    steps.append(("send_message_to_agent", {"agent_name": query["owner"] or f"Practice {query['id']}",
                                            "instructions": query["text"]}))
    name, arguments = steps[sum(message["role"] == "assistant" for message in messages)]
    call = {"id": f"call_{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
    return {"choices": [{"message": {"content": "", "tool_calls": [call]}}]}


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


def run_search(call: dict, tools: dict[str, experiments.Tool]) -> tuple[dict, str]:
    """Run a search: the query with what it found, and what the router is told."""
    name = call["function"]["name"]
    arguments, error = parse_tool_arguments(call["function"].get("arguments"))
    if name in tools:
        text, found = tools[name].answer(arguments)
        described = {"success": not error, "agents_found": found}
    else:
        result = (ToolResult(success=False, payload={"error": error}) if error
                  else handle_tool_call(name, arguments, call["id"]))
        text, described = format_tool_result(name, arguments, result), describe_search(result)
    return {"query": str(arguments.get("query") or "(no query)"), **described}, text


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


def trace_url(trace_id: str | None) -> str:
    """Where to see this request's trace in Langfuse; empty when nothing was traced, such as in a practice run."""
    link = getattr(get_langfuse(), "get_trace_url", None)
    if not trace_id or link is None:
        return ""
    try:
        return link(trace_id=trace_id) or ""
    except Exception:  # the link helps a reviewer; it must never cost a paid row
        return ""


def send_scores(routing, row: dict) -> None:
    """Put the verdict on the trace, so charts can add it up and a failure explains itself."""
    verdict = {"should_pick": row["owner"] or "a new agent", "picked": row["chosen"], "outcome": row["outcome"]}
    routing.update(output=verdict)
    scores = {
        "routing_correct": row["outcome"] == "correct",
        "duplicate_agent": row["outcome"] == "duplicate",
        "active_agents_count": row["agents_listed"],
    }
    if row["first_prompt_tokens"] != "":
        scores["first_prompt_tokens"] = row["first_prompt_tokens"]
    if any(row["id"] in ids for ids in LIVE["look_alikes"].values()):  # ids differ between request files
        scores["new_task_to_old_agent"] = row["outcome"] != "correct"
    if row["owner"]:
        scores["right_agent_seen"] = ("In the list" if row["owner_listed"] else
                                      "Found by search" if row["owner_found"] else "Missed")
    trace_id = getattr(routing, "trace_id", None)  # absent when Langfuse could not start
    for name, value in scores.items():
        kind = {"value": value, "data_type": "CATEGORICAL"} if isinstance(value, str) else {
            "value": float(value), "data_type": "NUMERIC"}
        with tracing_only():
            get_langfuse().create_score(name=name, trace_id=trace_id, **kind)


async def route(query: dict, messages: list, experiment: experiments.Experiment, n: int, known: set[str],
                cache_key: str, practice: bool, slots: asyncio.Semaphore, search_method: str | None = None,
                run_tags: tuple[str, ...] = ()) -> dict:
    """Run one request, as one trace, until the router's first dispatch.

    ``search_method`` ranked the list: as the app traces it, None when nothing was ranked.
    """
    listed = re.search(r"<active_agents>\n(.*?)\n</active_agents>", messages[0]["content"], re.S).group(1)
    listed_names = [unescape(name) for name in re.findall(r'<agent name="([^"]*)"', listed)]
    owner = query["owner"] and agent_slug(query["owner"])
    row = dict.fromkeys(results_file.COLUMNS, "") | {
        "id": query["id"], "kind": query["kind"], "owner": query["owner"] or "", "outcome": "error",
        "owner_listed": owner in map(agent_slug, listed_names) if owner else "", "calls": 0,
        "agents_listed": listed.count("<agent "), "list_chars": len(listed), "input_tokens": 0, "output_tokens": 0}
    own_tools = {tool.name: tool for tool in experiment.tools}
    system, tools = request_config(experiment)
    searchable = {*own_tools, *(["search_agents"] if search_is_offered() else [])}
    messages, names, searches, found, dispatches = list(messages), [], [], [], []
    async with slots:
        started = time.time()
        try:
            mode = get_settings().router_roster
            tags = ("t5", f"arm:{get_settings().variant}", f"roster:{mode}", f"world:{n}", f"kind:{query['kind']}", *run_tags)
            # The request is synthetic, so its text is sent even when content capture is off.
            with (new_trace("t5-routing", *tags, metadata={"step_id": query["id"]}),
                  traced_observation("t5.routing", input=query["text"]) as routing):
                row["trace_url"] = trace_url(getattr(routing, "trace_id", None))  # also for a request that errors
                with tracing_only():
                    routing.update(metadata={
                        "router_roster": mode, "search_method": search_method, "roster_size": len(known),
                        "roster_names_shown": listed_names, "roster_tokens_est": estimate_tokens(listed)})
                while row["calls"] < MAX_CALLS and not names:
                    response = (practise(query, messages, tools) if practice
                                else await ask(messages, system, tools, cache_key))
                    row["calls"] += 1
                    usage = response.get("usage") or {}
                    if row["calls"] == 1:
                        row["first_prompt_tokens"] = usage.get("prompt_tokens", "")
                        row["first_cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", "")
                        row["model_returned"] = response.get("model", "")
                    row["input_tokens"] += usage.get("prompt_tokens", 0)
                    row["output_tokens"] += usage.get("completion_tokens", 0)
                    message = response["choices"][0]["message"]
                    calls = message.get("tool_calls") or []
                    names = dispatched(calls)
                    with tracing_only():  # before this reply's own searches run: it was written without them
                        dispatches = describe_dispatches(names, known, listed_names, found)
                    row["chosen_was_seen"] = (
                        agent_slug(names[0]) in map(agent_slug, listed_names + found) if names else "")
                    if not calls:
                        row["reply"] = (message.get("content") or "")[:200]
                        break
                    messages.append({"role": "assistant", "content": message.get("content") or "", "tool_calls": calls})
                    for call in calls:
                        result = '{"status": "delivered"}'
                        if call["function"]["name"] == "send_message_to_user":
                            row["reply"] = call["function"]["arguments"][:200]
                        if call["function"]["name"] in searchable:
                            search, result = run_search(call, own_tools)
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
        row["seconds"] = round(time.time() - started, 1)
    return row


def load_queries(path: Path, ids: list[str] | None) -> list[dict]:
    """A misspelt owner would make right answers score as wrong, so mistakes must fail before any paid request."""
    queries = yaml.safe_load(path.read_text(encoding="utf-8"))["queries"]
    unknown = set(ids or ()) - {query["id"] for query in queries}
    if unknown:
        raise SystemExit(f"{path.name} has no request {', '.join(sorted(unknown))}.")
    known = {agent_slug(owner["name"]) for owner in QUERIES["owner_agents"]}
    unowned = [query["id"] for query in queries if query["owner"] and agent_slug(query["owner"]) not in known]
    if unowned:
        raise SystemExit(f"No agent in the worlds owns {', '.join(unowned)}. Check the owner names.")
    return [query for query in queries if not ids or query["id"] in ids]


def check_budget(planned: int, spent: int, limit: int | None) -> None:
    plan = f"This run makes {planned} requests of up to {MAX_CALLS} paid model calls each"
    if spent:
        plan += f", and {spent} already in the file count too"
    if limit is None or planned + spent > limit:
        raise SystemExit(f"{plan}. Allow it with --max-requests {planned + spent}, or use --practice.")
    print(f"{plan}.")


def agent_list(experiment: experiments.Experiment, text: str) -> tuple[str, str | None]:
    """The <active_agents> for ``text``, and the method that ranked it: None for a list the app did not rank."""
    if experiment.agent_list:
        return experiment.agent_list(), None
    listing = render_active_agents(text)
    return listing.text, listing.search_method


def check_model(experiment: experiments.Experiment) -> None:
    """A paid run by meaning needs the model: the app would quietly rank by BM25, and the run be mislabelled."""
    method = experiment.settings.get("router_search", APP_DEFAULTS["router_search"])
    if method == "bm25":
        return
    reason = agent_search.embedding_unavailable()
    if reason is not None:
        raise SystemExit(f"router_search={method} needs the embedding model, which could not load ({reason}). "
                         "Install it with pip install -r server/requirements.txt, or use --practice.")


def check_committed(out: Path) -> None:
    """Each row records the commit it tested, so a paid run must not test code that commit does not hold."""
    try:
        changed = observability.uncommitted_files()
    except Exception as exc:
        raise SystemExit(f"Could not ask git whether the code is committed ({exc}). Run from a git checkout.")
    # What runs write is not code: its own results file, and the manifests of earlier runs.
    changed = [path for path in changed
               if path.resolve() != out.resolve() and not path.resolve().is_relative_to(manifest.MANIFESTS_DIR.resolve())]
    if changed:
        names = ", ".join(os.path.relpath(path, observability._REPO_ROOT) for path in changed)
        raise SystemExit(f"These files are not committed: {names}. Commit them first, so the results can name the "
                         "code that made them; or use --practice.")


def retrieval(experiment: experiments.Experiment) -> dict:
    """How agents are ranked for the router, if they are at all."""
    settings = get_settings()
    if settings.router_roster != "shortlist" and not experiment.tools:
        return dict.fromkeys(("search_method", "embedding_model", "fastembed", "card_text"), manifest.NOT_USED)
    embeds = settings.router_search != "bm25"
    card_text = inspect.getsource(agent_search._card_text)
    return {"search_method": settings.router_search,
            "embedding_model": agent_search.EMBEDDING_MODEL if embeds else manifest.NOT_USED,
            "fastembed": manifest.version_of("fastembed") if embeds else manifest.NOT_USED,
            "card_text": hashlib.sha256(card_text.encode()).hexdigest()[:12]}


def run_manifest(args: argparse.Namespace, experiment: experiments.Experiment, commit: str, planned: int) -> dict:
    """Everything that decides what the router is sent. Call it once the experiment's settings apply."""
    started = manifest.utc_now()
    system, tools = request_config(experiment)
    settings = get_settings()
    return manifest.build(
        run={"run_id": manifest.run_id(args.experiment, started, commit), "experiment": args.experiment,
             "started_at": started.isoformat(), "requests_planned": planned},
        commit=commit,
        config={"model": MODEL, "system_prompt": system, "tools": tools,
                **({"examples": inspect.getsource(inspect.getmodule(experiment.examples))} if experiment.examples else {}),
                "settings": {"router_roster": settings.router_roster, "router_search": settings.router_search,
                             "max_calls": MAX_CALLS, "parallel": PARALLEL, "attempts": ATTEMPTS,
                             "temperature": TEMPERATURE}},
        retrieval=retrieval(experiment),
        data={"queries": manifest.file_entry(args.queries),
              "gates": {**manifest.file_entry(EVALS_DIR / "gates.yaml"), "targets": LIVE},
              "roster_gen": manifest.file_entry(EVALS_DIR / "roster_gen.py"),
              "sizes": args.sizes, "repeats": args.repeats},
        env=manifest.environment(),
    )


def app_version() -> dict:
    """The app under every experiment. Call it with the app's default settings."""
    commit = observability.resolve_release() or os.getenv("LANGFUSE_RELEASE") or "unknown"
    return {"app_commit": commit,
            "app_prompt": prompt_version(json.dumps([build_system_prompt(), get_tool_schemas()], sort_keys=True))}


async def main(args: argparse.Namespace) -> None:
    settings = get_settings()
    queries = load_queries(args.queries, args.ids)
    if args.practice and args.out:
        raise SystemExit("A practice run saves nothing, so it takes no --out.")
    if not args.practice and not observability._keys_configured():
        raise SystemExit("Langfuse is not set up, and every paid run is traced. Set its keys in .env, or use --practice.")
    args.out = args.out or results_file.RESULTS_DIR / f"{args.experiment}.csv"
    if not args.practice:
        check_committed(args.out)
    if args.practice:
        args.out = Path(tempfile.mkdtemp(dir=WORK_DIR)) / "practice.csv"
        observability.set_langfuse_client(observability._NoopLangfuse())
    if not args.practice:
        check_model(experiments.load(args.experiment))
    spent = results_file.prepare(args.out)
    planned = len(args.sizes) * len(args.repeats) * len(queries)
    if not args.practice:
        check_budget(planned, spent, args.max_requests)

    vars(settings).update(APP_DEFAULTS)
    run = {"experiment": args.experiment, "model": MODEL, "queries": args.queries.stem, **app_version()}
    experiment = experiments.load(args.experiment)
    for name, value in experiment.settings.items():
        setattr(settings, name, value)
    settings.variant = args.experiment
    slots = asyncio.Semaphore(PARALLEL)
    this_run = run_manifest(args, experiment, run["app_commit"], planned)
    run_id, version = this_run["run"]["run_id"], this_run["config_version"]
    if args.practice:
        print(f"Practice: config_version {version}. No manifest is written.")
        run_id = "practice"
    else:
        print(f"Manifest: {os.path.relpath(manifest.write(this_run), observability._REPO_ROOT)} "
              f"(config_version {version})", flush=True)
    run.update(run_id=run_id, config_version=version)
    run_tags = () if args.practice else (f"run:{run_id}", f"config:{version}")

    async def route_and_save(query: dict, prompt: list, method: str | None, n: int, repeat: int, known: set[str]) -> None:
        cache_key = f"{args.experiment}-{n}-{repeat}"
        row = await route(query, prompt, experiment, n, known, cache_key, args.practice, slots, method, run_tags)
        results_file.append({**row, **run, "agents": n, "repeat": repeat}, args.out)  # at once, so a stopped run keeps it

    for n in args.sizes:
        for repeat in args.repeats:
            # Each repeat is a different world, and every experiment gets the same ones.
            settings.repeat = settings.seed = str(repeat)
            world = Path(WORK_DIR) / f"{n}-{repeat}"
            known = {agent_slug(name) for name in make_world(n, world, seed=repeat)}
            roster._agent_roster = roster.AgentRoster(world / "execution_agents" / "roster.json")
            log_store._execution_agent_logs = log_store.ExecutionAgentLogStore(world / "execution_agents")
            lists = [agent_list(experiment, query["text"]) for query in queries]
            await asyncio.gather(*(
                route_and_save(query, first_message(experiment, query["text"], text), method,
                               n, repeat, known)
                for query, (text, method) in zip(queries, lists)))
            print(f"{n} agents, repeat {repeat}: done", flush=True)
    flush_tracing()
    if not args.practice:
        manifest.finish(this_run, manifest.utc_now())
    if args.practice:
        print("Practice only: these answers are scripted, so the totals say nothing about the experiment.")
    report.main(args.out)


def cli(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=experiments.NAMES)
    parser.add_argument("--practice", action="store_true", help="scripted router: free, saves nothing, sends no traces")
    parser.add_argument("--max-requests", type=int, help="the most requests the results file may hold after this run")
    parser.add_argument("--sizes", type=int, nargs="+", default=LIVE["agents"], help="numbers of agents")
    parser.add_argument("--repeats", type=int, nargs="+", default=list(range(1, LIVE["repeats"] + 1)),
                        help="which repeats, e.g. 2")
    parser.add_argument("--ids", nargs="+", help="only these requests")
    parser.add_argument("--queries", type=Path, default=QUERIES_PATH,
                        help="YAML file to take `queries:` from; the worlds stay the same. Default: as in gates.yaml")
    parser.add_argument("--out", type=Path, help="default: evals/results/<experiment>.csv")
    asyncio.run(main(parser.parse_args(argv)))


if __name__ == "__main__":
    cli(sys.argv[1:])
