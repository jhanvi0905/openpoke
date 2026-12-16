"""Build synthetic rosters (roster.json plus one log per agent) for the routing evals.

Importing this opens the app's stores, so set ``OPENPOKE_DATA_DIR`` first outside pytest.
"""

import json
import os
import random
from datetime import datetime, timedelta
from itertools import product
from pathlib import Path

import yaml

from server.services.execution.log_store import _encode_payload, agent_slug

EVALS_DIR = Path(__file__).resolve().parent
REQUESTS_DIR = EVALS_DIR / "requests"  # the request sets, one YAML file each
GATES = yaml.safe_load((EVALS_DIR / "gates.yaml").read_text(encoding="utf-8"))
QUERIES_PATH = EVALS_DIR.parent / GATES["queries"]
QUERIES = yaml.safe_load(QUERIES_PATH.read_text(encoding="utf-8"))
RECENT = GATES["K"]["recent"]  # the newest agents, which never own a query
START = datetime(2026, 11, 1, 9, 0)  # fixed, so a world never depends on today's date

# Same senders as the query owners, but topics no query could mean: nothing bought
# (Q12 asks for a supplier's price) and nothing scheduled (Q13 moves a plan to Sunday).
_SENDERS = ["Nital", "Rohan", "Meera", "Alex Chen", "Alex Rivera", "Sam", "Priya", "Jordan"]
_OTHERS = ["Dana", "Omar", "Lena", "Victor", "Grace", "Hugo"]
_TOPICS = [
    "address change", "parking permit", "onboarding checklist", "office keys", "conference badge",
    "passport scan", "newsletter signup", "profile photo", "shared folder", "logo feedback",
    "email signature", "contact details", "spam report", "VPN access", "timesheet correction",
    "photo album", "survey link", "library card", "internship referral", "password reset",
]
_KINDS = ["email", "follow up", "draft", "thread"]
_CITIES = ["Lisbon", "Oslo", "Denver", "Seoul", "Cairo", "Lima", "Dublin", "Prague"]
_SEARCHES = ["Restaurant Search", "Museum Search", "Hotel Search", "Coworking Search"]


def filler_names(seed: int) -> list[str]:
    """Every agent name that owns no query, in a seeded order."""
    names = [f"{who} {topic} {kind}" for who, topic, kind in product(_SENDERS + _OTHERS, _TOPICS, _KINDS)]
    names += [f"{city} {search}" for city, search in product(_CITIES, _SEARCHES)]
    random.Random(seed).shuffle(names)
    return names


def make_world(n: int, data_dir: Path, seed: int, queries: dict | None = None) -> list[str]:
    """Write ``n`` agents under ``data_dir/execution_agents`` and return their names, oldest first.

    Query owners are never among the ``RECENT`` newest agents. A world too small for
    every owner keeps the edited agent and a seeded sample of the others. The owners come
    from ``queries``, a loaded queries file, by default ``QUERIES``.
    """
    queries = queries or QUERIES
    rng = random.Random(seed)
    tasks = {owner["name"]: [owner["first_task"]] for owner in queries["owner_agents"]}
    edited = queries["edited_agent"]
    tasks[edited["name"]] += edited["later_tasks"]

    others = [name for name in tasks if name != edited["name"]]
    owners = [edited["name"], *rng.sample(others, min(len(others), n - RECENT - 1))]
    fillers = filler_names(seed)[: n - len(owners)]
    older = owners + fillers[RECENT:]
    rng.shuffle(older)
    names = older + fillers[:RECENT]
    if len(names) != n:
        raise ValueError(f"cannot build {n} agents")

    directory = Path(data_dir) / "execution_agents"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "roster.json").write_text(json.dumps(names, indent=2), encoding="utf-8")
    for position, name in enumerate(names):
        when = START + timedelta(minutes=10 * position)
        lines = []
        for task in tasks.get(name, [f"Handle this: {name}."]):
            for tag, text in (("agent_request", task), ("agent_response", "Done.")):
                lines.append(f'<{tag} timestamp="{when:%Y-%m-%d %H:%M:%S}">{_encode_payload(text)}</{tag}>\n')
                when += timedelta(seconds=30)
        path = directory / f"{agent_slug(name)}.log"
        path.write_text("".join(lines), encoding="utf-8")
        os.utime(path, (when.timestamp(), when.timestamp()))
    return names
