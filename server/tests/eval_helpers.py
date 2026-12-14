"""Shared by the routing baseline tests: pass marks, name variants and dispatching."""

import asyncio
import json
from pathlib import Path

from evals.roster_gen import GATES
from server.agents.interaction_agent.tools import send_message_to_agent

T1, T2, SPRAWL = (GATES["deterministic"][name] for name in ("T1", "T2", "sprawl"))


def variants(name: str) -> list[str]:
    """Six spellings that differ only in case, spacing and punctuation, so they share a slug."""
    return [name, name.upper(), name.lower(), name.replace(" ", "  "), name.replace(" ", "-"), f"{name}!"]


def saved_entries(directory: Path) -> int:
    """How many agents roster.json holds, whatever each entry looks like."""
    return len(json.loads((directory / "roster.json").read_text(encoding="utf-8")))


def dispatch(names: list[str]) -> list:
    """Send one message to each name, inside an event loop, and return the results."""

    async def run():
        results = [send_message_to_agent(name, "Check this.") for name in names]
        await asyncio.gather(*(asyncio.all_tasks() - {asyncio.current_task()}))
        return results

    return asyncio.run(run())
