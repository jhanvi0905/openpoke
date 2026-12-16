"""Compare every experiment with the live targets in gates.yaml. Reads saved files; makes no model calls.

    python -m evals.report

A target is "open" while requests without an answer could still decide it.
"""

import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

import yaml

from evals.results_file import NOT_RECORDED, RESULTS_DIR, final, load

# Read here, not through roster_gen, which opens the app's data folders.
EVALS_DIR = Path(__file__).resolve().parent
REQUESTS_DIR = EVALS_DIR / "requests"
GATES = yaml.safe_load((EVALS_DIR / "gates.yaml").read_text(encoding="utf-8"))
LIVE = GATES["live"]
MAIN_QUERIES = Path(GATES["queries"]).stem
PAIRED = GATES["paired"]


def look_alikes(queries: str) -> list[str]:
    """The new tasks of a request file that look like an existing agent's, as gates.yaml lists them."""
    return LIVE["look_alikes"].get(queries, [])


def look_alike_label(queries: str) -> str:
    return "/".join(look_alikes(queries))


def main(path: Path = RESULTS_DIR) -> None:
    """``path`` is one results file or a folder of them."""
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    rows = final([{**row, "experiment": label(file, row)} for file in files for row in load(file)])
    names = sorted({row["experiment"] for row in rows})
    for name in names:
        ours = [row for row in rows if row["experiment"] == name]
        for queries in sorted({row["queries"] for row in ours}, key=lambda queries: queries != MAIN_QUERIES):
            shown_as = name if queries == MAIN_QUERIES else f"{name} {queries}"  # one line per request file
            print_queries(shown_as, queries, [row for row in ours if row["queries"] == queries])
        print_runs(name, ours)
    print_paired(rows)
    print_versions(names, rows)
    print_models(names, rows)


def label(file: Path, row: dict) -> str:
    """A second run of the same requests goes in `<experiment>_<suffix>.csv`, so it is reported beside the first,
    not hidden behind it."""
    return file.stem if file.stem.startswith(f"{row['experiment']}_") else row["experiment"]


def print_queries(name: str, queries: str, rows: list[dict]) -> None:
    expected = load_expected(queries)
    if not expected:  # nothing to judge, such as the held-out new tasks
        answered = [row for row in rows if row["outcome"] != "error"]
        right = sum(row["outcome"] == "correct" for row in answered)
        print(f"{name}: right {right}/{len(answered)}  errors {len(rows) - len(answered)}")
        print_wrong_answers(name, rows)
        print()
        return
    counts = {}
    for size in sorted({*LIVE["agents"], *(int(row["agents"]) for row in rows)}):
        c = counts[size] = count([row for row in rows if int(row["agents"]) == size])
        if not c["requests"]:
            continue
        print(f"{name:<13} {size:>4} agents"
              f"  existing tasks right {c['right']}/{c['existing']}"
              f"  duplicates {c['duplicates']:>2}"
              f"  {look_alike_label(queries)} wrong {c['wrong']}/{c['look_alikes']}"
              f"  errors {c['errors']}"
              f"  model calls {c['calls']}"
              f"  median first prompt {c['first_prompt_tokens']}, all prompts {c['input_tokens']}")
    if queries != PAIRED["queries"]:  # judged against its baseline run instead, by print_paired
        print(f"{name} targets: {judge(counts, queries, *expected)}")
    why = Counter(filter(None, map(why_duplicated, rows)))
    if why and any(map(searched, rows)):  # without a search tool there is only one reason
        print(f"{name} duplicates: " + ", ".join(f"{number} {reason}" for reason, number in sorted(
            why.items(), key=lambda item: REASONS.index(item[0]))))
    looked = [row for row in rows if row["owner"] and searched(row) and row["outcome"] != "error"]
    if looked:
        found = sum(row["owner_found"] == "True" for row in looked)
        print(f"{name} search: found the right agent in {found} of {len(looked)} existing-task runs that searched")
    print_wrong_answers(name, rows)
    print()


def load_expected(queries: str) -> tuple[int, int] | None:
    """How many existing tasks a full run has at each size, and how many look-alikes at all sizes."""
    path = REQUESTS_DIR / f"{queries}.yaml"
    if not path.exists():
        return None
    asked = yaml.safe_load(path.read_text(encoding="utf-8"))["queries"]
    existing = sum(bool(query["owner"]) for query in asked) * LIVE["repeats"]
    look_alike_runs = sum(query["id"] in look_alikes(queries) for query in asked) * LIVE["repeats"] * len(LIVE["agents"])
    return (existing, look_alike_runs) if existing else None


def count(rows: list[dict]) -> dict:
    """Errored rows only count as errors: never as right, wrong or a duplicate."""
    answered = [row for row in rows if row["outcome"] != "error"]
    existing = [row for row in answered if row["owner"]]
    look_alike_rows = [row for row in answered if row["id"] in look_alikes(row["queries"])]
    return {
        "requests": len(rows), "errors": len(rows) - len(answered),
        "right": sum(row["outcome"] == "correct" for row in existing), "existing": len(existing),
        "duplicates": sum(row["outcome"] == "duplicate" for row in existing),
        "wrong": sum(row["outcome"] != "correct" for row in look_alike_rows), "look_alikes": len(look_alike_rows),
        "calls": f"{mean(int(row['calls']) for row in answered):.1f}" if answered else "n/a",
        "first_prompt_tokens": median_tokens(answered, "first_prompt_tokens"),
        "input_tokens": median_tokens(answered, "input_tokens"),
    }


def median_tokens(rows: list[dict], column: str) -> str:
    values = [row[column] for row in rows]
    if NOT_RECORDED in values:
        return NOT_RECORDED
    numbers = [int(value) for value in values if value and int(value)]  # none when the provider sent no usage
    return f"{median(numbers):,.0f} tokens" if numbers else "n/a"


def verdict(bad: int, allowed: int, unanswered: int) -> str:
    if bad > allowed:
        return "missed"
    return "met" if bad + unanswered <= allowed else "open"


def judge(counts: dict[int, dict], queries: str, existing: int, look_alike_runs: int) -> str:
    def each_size(bad, allowed: int) -> str:
        return ", ".join(f"{size} {verdict(bad(counts[size]), allowed, existing - counts[size]['existing'])}"
                         for size in LIVE["agents"])

    right = each_size(lambda c: c["existing"] - c["right"], existing - LIVE["existing_right_min"])
    duplicates = each_size(lambda c: c["duplicates"], LIVE["duplicates_max"])
    judged = [counts[size] for size in LIVE["agents"]]
    wrong = verdict(sum(c["wrong"] for c in judged), LIVE["look_alikes_wrong_max"],
                    look_alike_runs - sum(c["look_alikes"] for c in judged))
    return (f"right >= {LIVE['existing_right_min']}: {right}; duplicates <= {LIVE['duplicates_max']}: {duplicates}; "
            f"{look_alike_label(queries)} wrong <= {LIVE['look_alikes_wrong_max']}: {wrong}")


def print_paired(rows: list[dict]) -> None:
    """Each experiment against the baseline run of the same requests, at each size (gates.yaml ``paired``)."""
    queries, base = PAIRED["queries"], PAIRED["baseline"]
    path = REQUESTS_DIR / f"{queries}.yaml"
    rows = [row for row in rows if row["queries"] == queries]
    if not path.exists() or not any(row["experiment"] == base for row in rows):
        return
    owners = {query["id"]: query["owner"] for query in yaml.safe_load(path.read_text(encoding="utf-8"))["queries"]}
    for name in sorted({row["experiment"] for row in rows} - {base}):
        for size in LIVE["agents"]:
            ours, theirs = (paired_counts([row for row in rows if row["experiment"] == arm and int(row["agents"]) == size],
                                          owners) for arm in (name, base))
            print(f"paired {queries}: {name} vs {base}, {size} agents: {paired_verdict(ours, theirs)}")
        print()


def majority(rows: list[dict]) -> str:
    """The outcome of more than half the answered runs of one request, "split" if none has that many."""
    answered = [paired_outcome(row) for row in rows if row["outcome"] != "error"]
    if not answered:
        return "unanswered"
    top, number = Counter(answered).most_common(1)[0]
    return top if number * 2 > len(answered) else "split"


def paired_outcome(row: dict) -> str:
    return "searched_and_chose_nothing" if row["outcome"] == "no_dispatch" and searched(row) else row["outcome"]


def paired_counts(rows: list[dict], owners: dict[str, str | None]) -> dict[str, int]:
    """How many requests, each scored by majority, fall into each count the paired target uses.

    A duplicate is not wrong here: issue #27 reports duplicates but never reverses a default on them."""
    scores = {qid: majority([row for row in rows if row["id"] == qid]) for qid in owners}
    return {
        "unanswered": sum(score == "unanswered" for score in scores.values()),
        "wrong": sum(score not in ("correct", "duplicate", "unanswered") for score in scores.values()),
        "new_tasks_to_old_agents": sum(not owners[qid] and score == "wrong_agent" for qid, score in scores.items()),
        "duplicates": sum(score == "duplicate" for score in scores.values()),
        "searched_and_chose_nothing": sum(score == "searched_and_chose_nothing" for score in scores.values()),
    }


def paired_verdict(ours: dict[str, int], theirs: dict[str, int]) -> str:
    """Each judged count against the baseline's plus its allowance, then the counts only reported.

    Open while a request has no answered run in either arm, since it could go either way."""
    parts = []
    for count in ("wrong", "new_tasks_to_old_agents"):
        allowed = theirs[count] + PAIRED[f"{count}_max_over_baseline"]
        result = "open" if ours["unanswered"] or theirs["unanswered"] else "met" if ours[count] <= allowed else "missed"
        parts.append(f"{count.replace('_', ' ')} {ours[count]} vs {theirs[count]} (<= {allowed}) {result}")
    for count in [*PAIRED["report_only"], "unanswered"]:
        parts.append(f"{count.replace('_', ' ')} {ours[count]} vs {theirs[count]}")
    return "; ".join(parts)


REASONS = ["right agent in the list", "right agent found by search", "right agent not found by search", "never searched"]


def searched(row: dict) -> bool:
    return row["searches"] not in ("", NOT_RECORDED)


def why_duplicated(row: dict) -> str | None:
    """How the router could have seen the right agent before it made a new one."""
    if row["outcome"] != "duplicate":
        return None
    if row["owner_listed"] == "True":
        return REASONS[0]
    if not searched(row):
        return REASONS[3]
    return REASONS[1] if row["owner_found"] == "True" else REASONS[2]


CAUSES = ["retrieval", "decision", "unknown"]


SHOWS_EVERY_AGENT = {"baseline", "same_item", "stricter_rule"}  # so the owner was listed, though not saved


def owner_listed(row: dict) -> str:
    if row["owner_listed"] == NOT_RECORDED and row.get("experiment") in SHOWS_EVERY_AGENT:
        return "True"
    return row["owner_listed"]


def cause(row: dict) -> str:
    """Why a request went to the wrong agent: the right one never reached the router (retrieval), or it did and the
    router chose another (decision). A new task sent to an existing agent had nothing to find, so it is a decision."""
    if not row["owner"] or "True" in (owner_listed(row), row["owner_found"]):
        return "decision"
    if NOT_RECORDED in (row["owner_listed"], row["owner_found"], row["searches"]):
        return "unknown"
    return "retrieval"


def yes_no(value: str, missing: str) -> str:
    return {"True": "yes", "False": "no", "": missing}.get(value, value)


def print_wrong_answers(label: str, rows: list[dict]) -> None:
    """Every wrong answer, with what the router had seen and a link to its trace, so each can be checked by hand."""
    wrong = sorted((row for row in rows if row["outcome"] not in ("correct", "error")),
                   key=lambda row: (CAUSES.index(cause(row)), row["id"], int(row["agents"]), int(row["repeat"])))
    if not wrong:
        return
    print(f"{label} wrong answers: {len(wrong)}")
    print("| request | agents | repeat | should go to | chose | owner listed? | searched for | owner found? | cause | trace |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for row in wrong:
        new = not row["owner"]
        cells = [row["id"], row["agents"], row["repeat"], row["owner"] or "a new agent", row["chosen"] or "(none)",
                 "n/a" if new else yes_no(owner_listed(row), "n/a"),
                 {"": "never"}.get(row["searches"], row["searches"].replace(" || ", "; ")),
                 "n/a" if new else yes_no(row["owner_found"], "not searched"),
                 cause(row), row.get("trace_url") or "none"]
        print("| " + " | ".join(str(cell).replace("|", "/") for cell in cells) + " |")
    groups = Counter((cause(row), row["id"]) for row in wrong)
    print(f"{label} causes: " + "; ".join(
        f"{reason} {sum(n for (c, _), n in groups.items() if c == reason)} ("
        + ", ".join(f"{query_id} ×{n}" for (c, query_id), n in sorted(groups.items()) if c == reason) + ")"
        for reason in CAUSES if any(c == reason for c, _ in groups)))


def print_runs(name: str, rows: list[dict]) -> None:
    """Each run with its config_version, whose manifest says exactly what the router was sent."""
    runs = dict.fromkeys((row.get("run_id", NOT_RECORDED), row.get("config_version", NOT_RECORDED)) for row in rows)
    shown = [NOT_RECORDED if run == NOT_RECORDED else f"{run} (config {version})" for run, version in runs]
    print(f"{name} runs: " + ", ".join(shown) + "\n")


def print_models(names: list[str], rows: list[dict]) -> None:
    """The model is pinned, but the provider names the one that answered; a different one means another router."""
    for name in names:
        other = Counter((row.get("model"), row.get("model_returned")) for row in rows if row["experiment"] == name
                        and NOT_RECORDED not in (row.get("model"), row.get("model_returned"))
                        and row.get("model_returned") and row.get("model_returned") != row.get("model"))
        for (asked, answered), number in sorted(other.items()):
            print(f"Warning: {name} asked for {asked}, but {number} rows have model_returned {answered}")


def print_versions(names: list[str], rows: list[dict]) -> None:
    """Warn when results come from different app versions, because then more than the idea differs."""
    versions = {name: sorted({(row["app_commit"], row["app_prompt"]) for row in rows if row["experiment"] == name})
                for name in names}
    every = {version for found in versions.values() for version in found}
    if len(every) < 2 or every == {(NOT_RECORDED, NOT_RECORDED)}:  # results before this runner recorded no version
        return
    prompts = {prompt for _, prompt in every}
    meaning = ("so their app versions cannot be compared" if NOT_RECORDED in prompts else
               "but the prompt and tools are the same" if len(prompts) == 1 else "and the prompt or tools differ")
    commits = "; ".join(f"{name}: {', '.join(dict.fromkeys(commit for commit, _ in found))}"
                        for name, found in versions.items())
    start = "some app versions were not recorded" if NOT_RECORDED in prompts else "results come from different app commits"
    print(f"Warning: {start}, {meaning}. {commits}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS_DIR)  # another folder, such as results/claude-sonnet-5-5
