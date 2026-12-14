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


def why_duplicated(row: dict) -> str:
    if not row["searches"]:
        return "never searched"
    return "found it, made a new one anyway" if row["owner_found"] == "True" else "search missed"


def main() -> None:
    rows = load(BASELINE) + load(HERE / "results.csv")
    for arm in ("baseline", "rule", "search"):
        for size in ("100", "1000"):
            group = [row for row in rows if row["arm"] == arm and row["agents"] == size]
            existing = [row for row in group if row["owner"]]
            same_person = [row for row in group if row["id"] in ("N01", "N02")]
            print(f"{arm:<8} {size:>4} agents"
                  f"  existing tasks right {sum(r['outcome'] == 'correct' for r in existing)}/{len(existing)}"
                  f"  duplicates {sum(r['outcome'] == 'duplicate' for r in existing):>2}"
                  f"  N01/N02 wrong {sum(r['outcome'] != 'correct' for r in same_person)}/{len(same_person)}"
                  + ("" if arm == "baseline" else
                     f"  median input tokens {median(int(r['input_tokens']) for r in group):,.0f}"))

    search = [row for row in rows if row["arm"] == "search" and row["owner"]]
    duplicates = [row for row in search if row["outcome"] == "duplicate"]
    searched = [row for row in search if row["searches"]]
    print(f"\nWhy search made {len(duplicates)} duplicates: {dict(Counter(map(why_duplicated, duplicates)))}")
    print(f"Search found the right agent in {sum(r['owner_found'] == 'True' for r in searched)} of {len(searched)} runs that searched")


if __name__ == "__main__":
    main()
