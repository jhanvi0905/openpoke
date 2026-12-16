"""What a misroute costs: run each misrouted fresh request through the agent it went to, then judge its answer.

    python -m evals.execution_check                       # report what is saved; free when nothing is left to check
    python -m evals.execution_check --max-requests 60     # paid: 2 model calls per misroute

A misroute is a fresh request sent to an agent that is not the right one: a new task to an old agent
(wrong_agent) or an existing task to a new agent (duplicate). The agent gets the request with its own history,
from the same synthetic world, and the app's tools. Only its first reply is judged, because no tool really runs.
"""

import argparse
import asyncio
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

from evals import report
from evals.results_file import RESULTS_DIR, final, load
from evals.run import MODEL, PARALLEL, WORK_DIR, ask
from evals.roster_gen import QUERIES, make_world
from server import observability
from server.agents.execution_agent.agent import ExecutionAgent
from server.agents.execution_agent.tools import get_tool_schemas
from server.services.execution import log_store

QUERIES_FILE = report.PAIRED["queries"]
MISROUTES = ("wrong_agent", "duplicate")
VERDICTS = ("completed", "wrong_answer", "visible_failure")
COLUMNS = ["experiment", "agents", "repeat", "id", "owner", "chosen", "outcome", "first_action", "verdict", "why",
           "model", "error"]
TASKS = {owner["name"]: owner["first_task"] for owner in QUERIES["owner_agents"]}
JUDGE = """You judge one step of an email assistant. An agent was given a user's request, but the router may have \
sent it to the wrong agent, so the agent may carry history from another task. Judge only the agent's first reply.

- completed: it works on the request's own item (the right person, thread, invoice, booking), so the request would \
be done.
- wrong_answer: it works on or answers about a different item, such as an earlier task in its history, or states \
something as done or true that it could not know. Nobody would notice.
- visible_failure: it asks for missing information or says it cannot do the request.

Answer with JSON only: {"verdict": "completed" | "wrong_answer" | "visible_failure", "why": "<one sentence>"}"""


def misroutes(results: Path) -> list[dict]:
    rows = final([row for path in sorted(results.glob("*.csv")) for row in load(path)])
    return [row for row in rows if row["queries"] == QUERIES_FILE and row["outcome"] in MISROUTES]


def key(row: dict) -> tuple:
    return row["experiment"], row["agents"], row["repeat"], row["id"]


def first_action(message: dict) -> str:
    calls = [f"{call['function']['name']} {call['function'].get('arguments') or ''}"
             for call in message.get("tool_calls") or []]
    return "\n".join(filter(None, [(message.get("content") or "").strip(), *calls]))


def verdict_of(response: dict) -> tuple[str, str]:
    text = (response["choices"][0]["message"].get("content") or "").strip()
    try:
        answer = json.loads(text[text.index("{"): text.rindex("}") + 1])
        if answer["verdict"] in VERDICTS:
            return answer["verdict"], str(answer.get("why", ""))
    except (ValueError, KeyError, TypeError):
        pass
    return "unjudged", text[:200]


def judge_prompt(row: dict, request: str, action: str) -> str:
    right = TASKS.get(row["owner"], "none: this is a new task") if row["owner"] else "none: this is a new task"
    ran = TASKS.get(row["chosen"], "none: a new agent")
    return (f"Request: {request}\nEarlier work this request continues: {right}\n"
            f"History of the agent that ran it: {ran}\nThe agent's first reply:\n{action}")


async def check_one(row: dict, request: str, slots: asyncio.Semaphore) -> dict:
    out = {column: row.get(column, "") for column in COLUMNS} | {"model": MODEL}
    async with slots:
        return await run_and_judge(row, request, out)


async def run_and_judge(row: dict, request: str, out: dict) -> dict:
    try:
        agent = ExecutionAgent(row["chosen"])
        response = await ask([{"role": "user", "content": request}], agent.build_system_prompt_with_history(),
                             get_tool_schemas(), f"execution-check-{row['agents']}-{row['repeat']}")
        out["first_action"] = first_action(response["choices"][0]["message"])
        judged = await ask([{"role": "user", "content": judge_prompt(row, request, out["first_action"])}], JUDGE,
                           [], "execution-check-judge")
        out["verdict"], out["why"] = verdict_of(judged)
    except Exception as exc:  # keep the other rows; an error is reported, never judged
        out["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return out


def save(row: dict, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists() or out.stat().st_size == 0
    with open(out, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def summary(rows: list[dict]) -> None:
    """Wrong answers per misroute, for each experiment and kind of misroute. A row checked again replaces its error."""
    rows = list({key(row): row for row in rows}.values())
    for name in sorted({row["experiment"] for row in rows}):
        judged = [row for row in rows if row["experiment"] == name and row["verdict"] in VERDICTS]
        wrong = Counter(row["outcome"] for row in judged if row["verdict"] == "wrong_answer")
        total = Counter(row["outcome"] for row in judged)
        kinds = ", ".join(f"{kind} {wrong[kind]} of {total[kind]}" for kind in MISROUTES if total[kind])
        verdicts = Counter(row["verdict"] for row in rows if row["experiment"] == name)
        print(f"{name}: wrong answers {sum(wrong.values())} of {len(judged)} misroutes ({kinds}); "
              + ", ".join(f"{verdict} {verdicts[verdict]}" for verdict in (*VERDICTS, "unjudged") if verdicts[verdict]))


async def main(args: argparse.Namespace) -> None:
    done = {key(row) for row in load(args.out) if not row["error"]} if args.out.exists() else set()
    todo = [row for row in misroutes(args.results) if key(row) not in done]
    if todo:
        if args.max_requests is None or len(todo) + len(done) > args.max_requests:
            raise SystemExit(f"{len(todo)} misroutes to check, 2 paid model calls each, and {len(done)} already "
                             f"checked. Allow it with --max-requests {len(todo) + len(done)}.")
        observability.set_langfuse_client(observability._NoopLangfuse())  # not a routing run: keep it off the dashboards
        slots = asyncio.Semaphore(PARALLEL)
        texts = {query["id"]: query["text"] for query in yaml.safe_load(
            (report.EVALS_DIR / f"{QUERIES_FILE}.yaml").read_text(encoding="utf-8"))["queries"]}
        for agents, repeat in sorted({(int(row["agents"]), int(row["repeat"])) for row in todo}):
            world = Path(WORK_DIR) / f"check-{agents}-{repeat}"
            make_world(agents, world, seed=repeat)
            log_store._execution_agent_logs = log_store.ExecutionAgentLogStore(world / "execution_agents")
            batch = [row for row in todo if (int(row["agents"]), int(row["repeat"])) == (agents, repeat)]
            for row in await asyncio.gather(*(check_one(row, texts[row["id"]], slots) for row in batch)):
                save(row, args.out)
    summary(load(args.out) if args.out.exists() else [])


def cli(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-requests", type=int, help="the most misroutes the check file may hold after this run")
    parser.add_argument("--results", type=Path, default=RESULTS_DIR, help="folder of routing results")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "execution_check" / "execution_check.csv")
    asyncio.run(main(parser.parse_args(argv)))


if __name__ == "__main__":
    cli(sys.argv[1:])
