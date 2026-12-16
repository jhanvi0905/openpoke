"""Check saved results against committed code. Reads saved files; no API key, no model calls.

    python -m evals.check_provenance                                # print the check
    python -m evals.check_provenance --out evals/results/provenance # and save it

Some values in a results row depend only on the code and the synthetic world, not on the model: how many agents the
router was shown, how long that list was, whether the right agent was in it, and whether each search the router made
returns the right agent. This rebuilds them with the current runner, which sends the same requests as the runners
that made the saved results (#16), and compares them with what was saved. A value saved as "not recorded" cannot be
checked and is counted apart.

The prompt itself is not saved, but the provider's count of its tokens is. A request's first prompt differs from the
baseline's for the same request only by what the experiment changed, so for an experiment that keeps the full list the
difference is one number for every request, and for one that shows a fixed list it is one number per world.
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from html import unescape
from pathlib import Path

from evals import experiments
from evals.results_file import NOT_RECORDED, RESULTS_DIR, load
from evals.run import APP_DEFAULTS, WORK_DIR, agent_list, run_search
from evals.roster_gen import EVALS_DIR, REQUESTS_DIR, make_world
from server.config import get_settings
from server.services.execution import log_store, roster
from server.services.execution.log_store import agent_slug

CHECKED = ["agents_listed", "list_chars", "owner_listed", "owner_found"]
CONTROLS = ["baseline", "short_list"]  # ran on committed code, so they must match in full


def use_world(n: int, repeat: int) -> None:
    world = Path(WORK_DIR) / f"{n}-{repeat}"
    if not (world / "execution_agents" / "roster.json").exists():
        make_world(n, world, seed=repeat)
    roster._agent_roster = roster.AgentRoster(world / "execution_agents" / "roster.json")
    log_store._execution_agent_logs = log_store.ExecutionAgentLogStore(world / "execution_agents")


def use_experiment(name: str, repeat: int) -> experiments.Experiment:
    experiment = experiments.load(name)
    settings = get_settings()
    vars(settings).update(APP_DEFAULTS)
    for key, value in experiment.settings.items():
        setattr(settings, key, value)
    settings.variant, settings.repeat, settings.seed = name, str(repeat), str(repeat)
    return experiment


def rebuild(row: dict, query: dict, experiment: experiments.Experiment) -> dict:
    """The values of ``row`` that the code and world decide, as the runner would save them."""
    text, _ = agent_list(experiment, query["text"])
    listed = re.search(r"<active_agents>\n(.*?)\n</active_agents>", f"<active_agents>\n{text}\n</active_agents>",
                       re.S).group(1)
    names = [unescape(name) for name in re.findall(r'<agent name="([^"]*)"', listed)]
    owner = query["owner"] and agent_slug(query["owner"])
    rebuilt = {"agents_listed": str(listed.count("<agent ")), "list_chars": str(len(listed)),
               "owner_listed": str(owner in map(agent_slug, names)) if owner else ""}
    if row["searches"] not in ("", NOT_RECORDED):
        tools = {tool.name: tool for tool in experiment.tools}
        found = []
        for search in row["searches"].split(" || "):
            arguments = {} if search == "(no query)" else {"query": search}
            call = {"id": "check", "function": {"name": "search_agents", "arguments": json.dumps(arguments)}}
            found += run_search(call, tools)[0]["agents_found"]
        rebuilt["owner_found"] = str(owner in map(agent_slug, found)) if owner else ""
    return rebuilt


def queries_of(stem: str) -> dict[str, dict]:
    import yaml

    return {query["id"]: query for query in
            yaml.safe_load((REQUESTS_DIR / f"{stem}.yaml").read_text(encoding="utf-8"))["queries"]}


def check(rows: list[dict]) -> dict:
    """Per experiment and column: rows that match, rows that differ, rows not recorded; and every mismatch."""
    result = defaultdict(lambda: {"columns": {column: {"match": 0, "differ": 0, "not recorded": 0, "not applicable": 0}
                                              for column in CHECKED}, "mismatches": []})
    groups = defaultdict(list)
    for row in rows:
        groups[row["experiment"], int(row["agents"]), int(row["repeat"])].append(row)
    for (name, n, repeat), group in sorted(groups.items()):
        experiment = use_experiment(name, repeat)
        use_world(n, repeat)
        for row in group:
            rebuilt = rebuild(row, queries_of(row["queries"])[row["id"]], experiment)
            columns = result[name]["columns"]
            for column in CHECKED:
                if row[column] == NOT_RECORDED:
                    columns[column]["not recorded"] += 1
                elif column not in rebuilt:
                    columns[column]["not applicable"] += 1
                elif row[column] == rebuilt[column]:
                    columns[column]["match"] += 1
                else:
                    columns[column]["differ"] += 1
                    result[name]["mismatches"].append(
                        {"queries": row["queries"], "agents": n, "repeat": repeat, "id": row["id"], "column": column,
                         "saved": row[column], "rebuilt": rebuilt[column]})
    return dict(result)


def prompt_offsets(rows: list[dict]) -> dict[str, dict]:
    """Each experiment's first prompt tokens minus the baseline's for the same request: the distinct values, overall
    and per world. Rows whose tokens were not saved are left out."""
    def key(row):
        return row["queries"], row["agents"], row["repeat"], row["id"]

    baseline = {key(row): row for row in rows if row["experiment"] == "baseline"}
    offsets = {}
    for name in sorted({row["experiment"] for row in rows} - {"baseline"}):
        overall, worlds = set(), defaultdict(set)
        for row in rows:
            base = baseline.get(key(row))
            if row["experiment"] != name or not base or NOT_RECORDED in (row["first_prompt_tokens"],
                                                                         base["first_prompt_tokens"]):
                continue
            if "" in (row["first_prompt_tokens"], base["first_prompt_tokens"]):
                continue
            difference = int(row["first_prompt_tokens"]) - int(base["first_prompt_tokens"])
            overall.add(difference)
            worlds[f"{row['agents']} agents, repeat {row['repeat']}"].add(difference)
        if overall:
            offsets[name] = {"overall": sorted(overall), "per world": {w: sorted(v) for w, v in sorted(worlds.items())}}
    return offsets


def render(result: dict, offsets: dict) -> str:
    lines = ["What the router was shown, rebuilt from the current runner and compared with each saved row.", ""]
    for name, checked in sorted(result.items()):
        role = " (control: ran on committed code)" if name in CONTROLS else ""
        lines.append(f"{name}{role}")
        for column, counts in checked["columns"].items():
            judged = counts["match"] + counts["differ"]
            parts = [f"{counts['match']} of {judged} rows match" if judged else "nothing to check"]
            parts += [f"{counts[label]} {label}" for label in ("not recorded", "not applicable") if counts[label]]
            lines.append(f"  {column}: " + ", ".join(parts))
        for mismatch in checked["mismatches"]:
            lines.append("  mismatch: {queries} {agents} agents repeat {repeat} {id} {column}: saved {saved}, "
                         "rebuilt {rebuilt}".format(**mismatch))
        lines.append("")
    lines.append("First prompt tokens minus the baseline's for the same request (one value means one fixed change):")
    for name, found in offsets.items():
        per_world = "; ".join(f"{world}: {', '.join(map(str, values))}" for world, values in found["per world"].items())
        lines.append(f"  {name}: {len(found['overall'])} distinct value(s) overall. Per world: {per_world}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> str:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=RESULTS_DIR, help="a results file or a folder of them")
    parser.add_argument("--out", type=Path, help="folder to save check.txt and check.json in")
    args = parser.parse_args(argv)
    files = sorted(args.results.glob("*.csv")) if args.results.is_dir() else [args.results]
    rows = [row for file in files for row in load(file)]
    result, offsets = check(rows), prompt_offsets(rows)
    text = render(result, offsets)
    print(text, end="")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "check.txt").write_text(text, encoding="utf-8")
        (args.out / "check.json").write_text(json.dumps({"columns": result, "prompt_offsets": offsets}, indent=2) + "\n",
                                             encoding="utf-8")
    return text


if __name__ == "__main__":
    main(sys.argv[1:])
