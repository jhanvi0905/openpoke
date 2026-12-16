"""The columns of every results file, and how its rows are read."""

import csv
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"
NOT_RECORDED = "not recorded"  # the run was made before this column existed
COLUMNS = [
    "experiment", "model", "queries", "agents", "repeat", "id", "kind", "owner", "chosen", "outcome",
    "all_dispatched", "searches", "owner_listed", "owner_found", "chosen_was_seen", "calls", "agents_listed",
    "list_chars", "first_prompt_tokens", "first_cached_tokens", "input_tokens", "output_tokens", "seconds",
    "reply", "model_returned", "app_commit", "app_prompt", "error", "trace_url", "run_id", "config_version",
]


def load(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def prepare(path: Path) -> int:
    """How many requests the file holds. A bad path or a foreign file must fail before any paid request."""
    path.touch()
    with open(path, newline="", encoding="utf-8") as handle:
        header = next(csv.reader(handle), None)
    if header and header != COLUMNS:
        raise SystemExit(f"{path} has other columns, so this runner cannot add rows to it. Choose another --out.")
    return len(load(path))


def append(row: dict, path: Path) -> None:
    """Never overwrites: rows are paid for, and their count is the spend."""
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        if path.stat().st_size == 0:
            writer.writeheader()
        writer.writerow(row)


def final(rows: list[dict]) -> list[dict]:
    """One row per request: its first answer, or its error if it never got one."""
    kept = {}
    for row in rows:
        key = row["experiment"], row["queries"], row["agents"], row["repeat"], row["id"]
        if key not in kept or kept[key]["outcome"] == "error":
            kept[key] = row
    return list(kept.values())
