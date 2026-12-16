"""Compare the ways of finding an agent offline: no router, no model call, no API key.

    python -m evals.compare_search                         # the 24 requests in routing_queries.yaml
    python -m evals.compare_search --queries <file.yaml>   # any queries file in the same format

For each method, world size and seed this reports whether the owner is among the 10 agents the
short list shows (the 5 best matches for the request, then the 5 used last), the owner's rank for every
search the router wrote in a live run, and where the trap agents of look-alike requests rank.
A queries file without ``owner_agents`` is run in the worlds of routing_queries.yaml.

    python -m evals.compare_search --queries <file.yaml> --check   # reject unfit requests before a paid run

``--check`` writes nothing and fails if any request cannot fairly test routing (issue #28): an agent
that owns no request ranks above its owner, by BM25 or embeddings, in any world; or the request shares
nothing with its owner's history but a person's name, so it reads as a new task for that person.

Writes evals/results/search/<queries>.csv (one row per request), <queries>_router.csv (one row per
router search) and <queries>.md (the summary), replacing earlier copies. They are kept out of
evals/results itself, where every CSV is a live run's answers.
"""

import argparse
import csv
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

if "server" not in sys.modules:  # the app opens its stores on import, so keep them out of the real data
    os.environ["OPENPOKE_DATA_DIR"] = tempfile.mkdtemp(prefix="openpoke-search-")

import yaml  # noqa: E402

from evals.roster_gen import _OTHERS, _SENDERS, EVALS_DIR, GATES, QUERIES, QUERIES_PATH, make_world  # noqa: E402
from server.services.execution import agent_search, log_store, roster  # noqa: E402
from server.services.execution.log_store import agent_slug  # noqa: E402

METHODS = list(agent_search.SEARCH_METHODS)
SIZES = GATES["live"]["agents"]
SEEDS = [1, 2, 3]  # the worlds of the live runs: repeat r uses seed r
PASS_SIZE = 1000
PASS_MARK = GATES["deterministic"]["T2"]["recall_at_10_min"]
# Look-alike requests and the agent each could be mistaken for. Read from a query's ``trap`` or
# ``looks_like`` field when it has one; these two are only named in comments in routing_queries.yaml.
TRAPS = {"N01": "Meera invoice 4821", "N02": "Nital project budget reply"}


def _trap(query: dict) -> str | None:
    return query.get("trap") or query.get("looks_like") or TRAPS.get(query["id"])
ROUTER_SEARCHES = EVALS_DIR / "results" / "short_list.csv"


def compare(queries: dict, sizes=SIZES, seeds=SEEDS, methods=METHODS, embed=None, router_searches=(),
            work_dir: Path | None = None) -> tuple[list[dict], list[dict]]:
    """Rank every request, and every router search, in each world. Returns (request rows, search rows)."""
    worlds = queries if "owner_agents" in queries else QUERIES
    work_dir = Path(work_dir or tempfile.mkdtemp(prefix="openpoke-search-"))
    requests, searches = [], []
    traps = {query["id"]: _trap(query) for query in queries["queries"]}
    for n in sizes:
        for seed in seeds:
            cards = _world(n, seed, worlds, work_dir)
            in_world = {agent_slug(card.name) for card in cards}
            newest = [agent_slug(card.name) for card in agent_search._used_last(cards)]  # as the short list does
            world = {"agents": n, "seed": seed}
            for method in methods:
                rank = _ranker(cards, method, embed)
                for query in queries["queries"]:
                    owner, trap = query.get("owner"), traps[query["id"]]
                    if owner and agent_slug(owner) not in in_world:
                        continue
                    ranked = rank(query["text"])
                    shown = list(dict.fromkeys(ranked[: agent_search.RELEVANT] + newest))
                    row = {"method": method, **world, "id": query["id"], "kind": query.get("kind", ""), "owner": owner or ""}
                    if owner:
                        row.update(owner_rank=_place(owner, ranked), listed=agent_slug(owner) in shown)
                    if trap and agent_slug(trap) in in_world:
                        row.update(trap=trap, trap_rank=_place(trap, ranked), trap_listed=agent_slug(trap) in shown)
                    requests.append(row)
                for written in router_searches:
                    if (int(written["agents"]), int(written["repeat"])) != (n, seed) or not written.get("searches"):
                        continue
                    target = written.get("owner") or traps.get(written["id"])
                    if not target or agent_slug(target) not in in_world:
                        continue
                    for search in written["searches"].split(" || "):
                        searches.append({
                            "method": method, **world, "id": written["id"],
                            "role": "owner" if written.get("owner") else "trap", "agent": target,
                            "search": search, "rank": _place(target, rank(search)),
                        })
    return requests, searches


def _world(n: int, seed: int, worlds: dict, work_dir: Path) -> list:
    """Build the world of ``n`` agents for ``seed``, point the app's stores at it, and return its cards."""
    directory = work_dir / f"{n}-{seed}"
    make_world(n, directory, seed, worlds)
    roster._agent_roster = roster.AgentRoster(directory / "execution_agents" / "roster.json")
    log_store._execution_agent_logs = log_store.ExecutionAgentLogStore(directory / "execution_agents")
    return agent_search._load_cards()


def _ranker(cards, method, embed):
    cache: dict[str, list] = {}

    def rank(text: str) -> list[str]:
        if text not in cache:
            cache[text] = [agent_slug(card.name) for card in agent_search.rank_cards(text, cards, method, embed)]
        return cache[text]

    return rank


def _filler_above(owner: str, ranked: list[str], owners: set[str]) -> str:
    """The best-ranked agent above the owner that owns no request, or "" if there is none."""
    slug = agent_slug(owner)
    above = ranked[: ranked.index(slug)] if slug in ranked else ranked
    return next((agent for agent in above if agent not in owners), "")


CHECK_METHODS = ["bm25", "embedding"]
PERSON_NAME_WORDS = set(agent_search._words(" ".join(_SENDERS + _OTHERS)))
FUNCTION_WORDS = set("""a an the and or but if so to of in on at by for from with about as into than then that this these
those it its is are was were be been do does did can could will would should may might i me my we our us you your
he she they them their his her what which who when where how any all some not no yes up out ll s""".split())


def check(queries: dict, sizes=SIZES, seeds=SEEDS, methods=CHECK_METHODS, embed=None,
          work_dir: Path | None = None) -> list[str]:
    """Why each unfit request cannot fairly test routing, one line per reason; empty when all pass."""
    worlds = queries if "owner_agents" in queries else QUERIES
    work_dir = Path(work_dir or tempfile.mkdtemp(prefix="openpoke-search-"))
    owned = [query for query in queries["queries"] if query.get("owner")]
    owners = {agent_slug(owner["name"]) for owner in worlds["owner_agents"]}
    outranked = defaultdict(list)
    for n in sizes:
        for seed in seeds:
            cards = _world(n, seed, worlds, work_dir)
            in_world = {agent_slug(card.name) for card in cards}
            for method in methods:
                rank = _ranker(cards, method, embed)
                for query in owned:
                    if agent_slug(query["owner"]) in in_world:
                        filler = _filler_above(query["owner"], rank(query["text"]), owners)
                        if filler:
                            outranked[query["id"], query["owner"], method].append(f"{filler} at {n}")
    problems = [f"{qid}: by {method}, a filler outranks {owner}: " + ", ".join(dict.fromkeys(found))
                for (qid, owner, method), found in outranked.items()]
    history = {owner["name"]: owner["first_task"] for owner in worlds["owner_agents"]}
    history[worlds["edited_agent"]["name"]] += " " + " ".join(worlds["edited_agent"]["later_tasks"])
    for query in owned:
        shared = _content(query["text"]) & _content(history[query["owner"]])
        if shared and shared <= PERSON_NAME_WORDS:
            problems.append(f"{query['id']}: shares only a name with {query['owner']}'s history: "
                            + ", ".join(sorted(shared)))
    return sorted(problems)


def _content(text: str) -> set[str]:
    return set(agent_search._words(text)) - FUNCTION_WORDS


def _place(name: str, ranked: list[str]) -> int | str:
    slug = agent_slug(name)
    return ranked.index(slug) + 1 if slug in ranked else "unranked"


def summary(requests: list[dict], searches: list[dict]) -> str:
    """The numbers the decision needs, as Markdown."""
    methods = list(dict.fromkeys(row["method"] for row in requests))
    sizes = sorted({row["agents"] for row in requests})
    seeds = sorted({row["seed"] for row in requests})
    owned = [row for row in requests if row["owner"]]
    lines = [
        f"Owner listed among the 10 shown (5 best matches, then the 5 used last). Pass mark: {PASS_MARK:.0%} "
        f"at {PASS_SIZE:,} agents, in every seed.", "",
        "| Method | Agents | " + " | ".join(f"Seed {seed}" for seed in seeds) + " | All seeds | Missed | Passes |",
        "|---" * (len(seeds) + 5) + "|",
    ]
    for method in methods:
        for n in sizes:
            rows = [row for row in owned if row["method"] == method and row["agents"] == n]
            cells, ok = [], True
            for seed in seeds:
                some = [row for row in rows if row["seed"] == seed]
                hit = sum(row["listed"] for row in some)
                cells.append(f"{hit}/{len(some)}")
                ok &= hit >= PASS_MARK * len(some)
            missed = defaultdict(int)
            for row in rows:
                missed[row["id"]] += not row["listed"]
            missed_text = ", ".join(f"{qid} ×{count}" if count > 1 else qid for qid, count in missed.items() if count)
            hits = sum(row["listed"] for row in rows)
            passes = ("yes" if ok else "no") if n == PASS_SIZE else "n/a"
            lines.append(f"| {method} | {n:,} | " + " | ".join(cells)
                         + f" | {hits}/{len(rows)} ({hits / len(rows):.0%}) | {missed_text or 'none'} | {passes} |")

    def ranks_table(title, rows, agent, key):
        """One row per request of the queries file and world size, one column per method."""
        rows = [row for row in rows if key in row]
        out = ["", title, "", f"| Request | {agent.capitalize()} | Agents | " + " | ".join(methods) + " |",
               "|---" * (len(methods) + 3) + "|"]
        for qid, name in dict.fromkeys((row["id"], row[agent]) for row in rows):
            for n in sizes:
                cells = []
                for method in methods:
                    found = [str(row[key]) for row in rows
                             if row["method"] == method and row["agents"] == n and row["id"] == qid]
                    cells.append(", ".join(found) or "-")
                out.append(f"| {qid} | {name} | {n:,} | " + " | ".join(cells) + " |")
        return out if rows else []

    seeds_text = ", ".join(map(str, seeds))
    lines += ranks_table(f"Owner's rank for the request itself, seeds {seeds_text}:", owned, "owner", "owner_rank")
    lines += ranks_table("Trap agent's rank for the look-alike request (reported only, never a fail), seeds "
                         f"{seeds_text}:", requests, "trap", "trap_rank")
    if searches:
        lines += ["", "Rank for each search the router wrote in the live short-list run "
                  "(owner, or the trap for a look-alike), in the world that run used:", "",
                  "| ID | Agents | Seed | Search | " + " | ".join(methods) + " |", "|---" * (len(methods) + 4) + "|"]
        seen = {}
        for row in searches:
            seen.setdefault((row["id"], row["agents"], row["seed"], row["search"]), {})[row["method"]] = row["rank"]
        for (qid, n, seed, search), ranks in sorted(seen.items(), key=lambda item: (item[0][0], item[0][1], item[0][2])):
            lines.append(f"| {qid} | {n:,} | {seed} | {search} | " + " | ".join(str(ranks.get(m, "-")) for m in methods) + " |")
    return "\n".join(lines) + "\n"


def _write(rows: list[dict], path: Path) -> None:
    columns = list(dict.fromkeys(column for row in rows for column in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, columns)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queries", type=Path, default=QUERIES_PATH)
    parser.add_argument("--router-searches", type=Path, default=ROUTER_SEARCHES,
                        help="a live run's results, whose 'searches' column is ranked too; 'none' to skip")
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--out", type=Path, default=EVALS_DIR / "results" / "search")
    parser.add_argument("--check", action="store_true", help="only check the requests, with BM25 and embeddings")
    args = parser.parse_args(argv)

    queries = yaml.safe_load(args.queries.read_text(encoding="utf-8"))
    if args.check:
        problems = check(queries, args.sizes, args.seeds)
        print("\n".join(problems) or f"All {len(queries['queries'])} requests pass.")
        raise SystemExit(1 if problems else 0)
    written = []
    if str(args.router_searches) != "none":
        with args.router_searches.open(encoding="utf-8") as file:
            ids = {query["id"] for query in queries["queries"]}
            written = [row for row in csv.DictReader(file) if row["id"] in ids]
    requests, searches = compare(queries, args.sizes, args.seeds, args.methods, router_searches=written)
    stem = args.queries.stem
    args.out.mkdir(parents=True, exist_ok=True)
    _write(requests, args.out / f"{stem}.csv")
    if searches:
        _write(searches, args.out / f"{stem}_router.csv")
    text = summary(requests, searches)
    header = (f"# Search methods on {args.queries.name}\n\nMade by `python -m evals.compare_search`. "
              f"Model for embeddings: {agent_search.EMBEDDING_MODEL}. Hybrid: reciprocal rank fusion, "
              f"k = {agent_search.RRF_K}.\n\n")
    (args.out / f"{stem}.md").write_text(header + text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
