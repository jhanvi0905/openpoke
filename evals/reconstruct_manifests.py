"""Write manifests for the runs made before the runner wrote them. No API key, no model calls.

    python -m evals.reconstruct_manifests     # writes evals/manifests/reconstructed/<name>.json

The prompt and tools are rendered by the current runner, which sends the same requests as the runners that made these
results (#16: all 1,659 saved requests were played back through both). The commit is the one tagged for the run.
The data files are hashed as they were at that commit. What could not be recovered is listed in each file.
"""

import hashlib
import json
import subprocess
from collections import Counter

import yaml

from evals import experiments, manifest
from evals.results_file import NOT_RECORDED, RESULTS_DIR, load
from evals.run import APP_DEFAULTS, ATTEMPTS, MODEL, PARALLEL, TEMPERATURE, request_config, retrieval
from server.config import get_settings

NOT_RECOVERED = "not recovered"
COMMON_GAPS = [
    "environment: package and Python versions were not saved",
    "started_at and finished_at: not saved; Langfuse has the trace times",
    "model_returned: taken from the results file, not from the run",
]
OLD_RECENT = ("the 5 recent agents were the 5 created last; since #21 they are the 5 used last. In these synthetic "
              "worlds each agent is used last when it is created, so they are the same agents")
OLD_BM25 = ("the earlier runner ranked with its own BM25 (AgentIndex in evals/experiments/agent_search/run.py); "
            "the app's BM25 returns the right agent exactly as saved for all 106 rows that searched "
            "(evals/results/provenance/check.txt)")
UNCOMMITTED = ("the run's code was not committed (release b0bc010-dirty). The commit is the closest one: the app is "
               "the same as b0bc010, and it is the first commit holding the runner. 90db656 changed only that "
               "runner's docstring")

RUNS = {
    "baseline": dict(commit="aea0d9e", tag="exp/baseline", queries="routing_queries", max_calls=3,
                     tags=["arm:baseline"], gaps=["max_calls was 3; it never used more than 2"]),
    "bm25_search": dict(commit="6101996", tag="exp/bm25_search", queries="routing_queries", max_calls=8,
                        tags=["arm:ask-v1"], gaps=[UNCOMMITTED, OLD_RECENT, OLD_BM25]),
    "stricter_rule": dict(commit="6101996", tag="exp/stricter_rule", queries="routing_queries", max_calls=8,
                          tags=["arm:rule-only-v1"], gaps=[UNCOMMITTED]),
    "same_item": dict(commit="f4cc6e0", tag="exp/same_item", queries="routing_queries", max_calls=8, tags=[],
                      gaps=["not traced in Langfuse", "model and model_returned were not saved"]),
    "short_list": dict(commit="2ae0599", tag="exp/short_list", queries="routing_queries", max_calls=8,
                       tags=["arm:shortlist"], gaps=[OLD_RECENT]),
    "short_list-held-out": dict(experiment="short_list", commit="602a2e6", tag="exp/short_list-held-out",
                                queries="held_out_queries", max_calls=8, tags=["arm:shortlist"], gaps=[OLD_RECENT]),
}


def at_commit(commit: str, path: str) -> dict:
    data = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=manifest.REPO_ROOT, capture_output=True,
                          check=True).stdout
    return {"path": path, "sha256": hashlib.sha256(data).hexdigest()}


def reconstruct(name: str, spec: dict) -> dict:
    experiment_name = spec.get("experiment", name)
    experiment = experiments.load(experiment_name)
    settings = get_settings()
    vars(settings).update(APP_DEFAULTS)
    for key, value in experiment.settings.items():
        setattr(settings, key, value)
    rows = [row for row in load(RESULTS_DIR / f"{experiment_name}.csv") if row["queries"] == spec["queries"]]
    system, tools = request_config(experiment)
    gates = subprocess.run(["git", "show", f"{spec['commit']}:evals/gates.yaml"], cwd=manifest.REPO_ROOT,
                           capture_output=True, check=True).stdout
    built = manifest.build(
        run={"run_id": NOT_RECORDED, "experiment": experiment_name, "started_at": NOT_RECOVERED,
             "requests_planned": len(rows)},
        commit=spec["commit"],
        config={"model": MODEL, "system_prompt": system, "tools": tools,
                "settings": {"router_roster": settings.router_roster, "router_search": settings.router_search,
                             "max_calls": spec["max_calls"], "parallel": PARALLEL, "attempts": ATTEMPTS,
                             "temperature": TEMPERATURE}},
        retrieval=retrieval(experiment),
        data={"queries": at_commit(spec["commit"], f"evals/{spec['queries']}.yaml"),
              "gates": {**at_commit(spec["commit"], "evals/gates.yaml"), "targets": yaml.safe_load(gates)["live"]},
              "roster_gen": at_commit(spec["commit"], "evals/roster_gen.py"),
              "sizes": sorted({int(row["agents"]) for row in rows}),
              "repeats": sorted({int(row["repeat"]) for row in rows})},
        env=None,
    )
    returned = Counter(row["model_returned"] for row in rows)
    return {**built, "reconstructed": True, "tag": spec["tag"], "langfuse_tags": spec["tags"],
            "model_returned": dict(returned), "not_recovered": [*spec["gaps"], *COMMON_GAPS]}


def main() -> None:
    folder = manifest.MANIFESTS_DIR / "reconstructed"
    folder.mkdir(parents=True, exist_ok=True)
    for name, spec in RUNS.items():
        built = reconstruct(name, spec)
        (folder / f"{name}.json").write_text(json.dumps(built, indent=2) + "\n", encoding="utf-8")
        print(f"{name}: commit {built['code']['commit']}, config_version {built['config_version']}")


if __name__ == "__main__":
    main()
