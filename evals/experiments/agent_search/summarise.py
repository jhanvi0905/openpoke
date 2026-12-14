"""Print the experiment's results next to the baseline. Reads saved files; makes no model calls.

    python -m evals.experiments.agent_search.summarise
"""

import csv
from collections import Counter
from pathlib import Path
from statistics import median

HERE = Path(__file__).parent
BASELINE = HERE.parents[1] / "results" / "t5_baseline.csv"


def load(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def final(rows: list[dict]) -> list[dict]:
    """One row per request: its first answer, or its error if it never got one.

    Running an errored request again fills its place. Running an answered one again changes nothing.
    """
    kept = {}
    for row in rows:
        key = row["arm"], row["agents"], row["repeat"], row["id"]
        if key not in kept or kept[key]["outcome"] == "error":
            kept[key] = row
    return list(kept.values())


def count(rows: list[dict]) -> dict:
    """Errored rows only count as errors: never as right, wrong or a duplicate."""
    answered = [row for row in rows if row["outcome"] != "error"]
    existing = [row for row in answered if row["owner"]]
    same_person = [row for row in answered if row["id"] in ("N01", "N02")]
    return {
        "right": sum(row["outcome"] == "correct" for row in existing), "existing": len(existing),
        "duplicates": sum(row["outcome"] == "duplicate" for row in existing),
        "wrong": sum(row["outcome"] != "correct" for row in same_person), "same_person": len(same_person),
        "errors": len(rows) - len(answered),
        "tokens": [int(row["input_tokens"]) for row in answered if row.get("input_tokens")],
    }


def verdict(bad: int, allowed: int, unanswered: int) -> str:
    """"open" means the requests without an answer could still decide it."""
    if bad > allowed:
        return "missed"
    return "met" if bad + unanswered <= allowed else "open"


def targets(counts: dict[str, dict]) -> str:
    """The live targets of spec #6, set before any run."""
    right = [f"{size} {verdict(c['existing'] - c['right'], 2, 60 - c['existing'])}" for size, c in counts.items()]
    duplicates = [f"{size} {verdict(c['duplicates'], 0, 60 - c['existing'])}" for size, c in counts.items()]
    wrong = verdict(sum(c["wrong"] for c in counts.values()), 2, 12 - sum(c["same_person"] for c in counts.values()))
    return (f"right >= 58/60: {', '.join(right)}; duplicates 0: {', '.join(duplicates)}; "
            f"N01/N02 wrong <= 2/12: {wrong}")


def why_duplicated(row: dict) -> str:
    if not row["searches"]:
        return "never searched"
    return "found it, made a new one anyway" if row["owner_found"] == "True" else "search missed"


def main(same_item: Path = HERE / "results_same_item.csv") -> None:
    routed = load(same_item) if same_item.exists() else []
    rows = final(load(BASELINE) + load(HERE / "results.csv") + routed)
    for arm in ("baseline", "rule", "search", "same-item"):
        if arm == "same-item" and not routed:
            print(f"{arm}: no results yet")
            continue
        counts = {}
        for size in ("100", "1000"):
            c = counts[size] = count([row for row in rows if row["arm"] == arm and row["agents"] == size])
            print(f"{arm:<9} {size:>4} agents"
                  f"  existing tasks right {c['right']}/{c['existing']}"
                  f"  duplicates {c['duplicates']:>2}"
                  f"  N01/N02 wrong {c['wrong']}/{c['same_person']}"
                  f"  errors {c['errors']}"
                  + (f"  median input tokens {median(c['tokens']):,.0f}" if c["tokens"] else ""))
        print(f"{arm} targets: {targets(counts)}")
    if routed:
        errored = sum(row["outcome"] == "error" for row in routed)
        answered = len({(r["agents"], r["repeat"], r["id"]) for r in routed if r["outcome"] != "error"})
        print(f"same-item: {len(routed)} requests routed, {errored} errored, {answered} of 144 answered")

    search = [row for row in rows if row["arm"] == "search" and row["owner"]]
    duplicates = [row for row in search if row["outcome"] == "duplicate"]
    searched = [row for row in search if row["searches"]]
    print(f"\nWhy search made {len(duplicates)} duplicates: {dict(Counter(map(why_duplicated, duplicates)))}")
    print(f"Search found the right agent in {sum(r['owner_found'] == 'True' for r in searched)} of {len(searched)} runs that searched")


if __name__ == "__main__":
    main()
