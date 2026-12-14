"""Simple agent roster management - just a list of agent names."""

import difflib
import json
import fcntl
import re
import time
from pathlib import Path
from typing import Iterable, Optional

from ...config import DATA_DIR
from ...logging_config import logger
from .log_store import agent_slug


SIMILAR_NAME_THRESHOLD = 0.8


def find_similar_name(name: str, existing: Iterable[str]) -> Optional[str]:
    """Return an existing roster name that looks like a near-duplicate of ``name``."""

    target = _normalize_name(name)
    if not target:
        return None
    best: Optional[str] = None
    best_score = 0.0
    for candidate in existing:
        if candidate == name:
            continue
        normalized = _normalize_name(candidate)
        if not normalized:
            continue
        score = 1.0 if normalized == target else difflib.SequenceMatcher(None, target, normalized).ratio()
        if score >= SIMILAR_NAME_THRESHOLD and score > best_score:
            best, best_score = candidate, score
    return best


def _normalize_name(name: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", (name or "").lower()).split())


class AgentRoster:
    """Simple roster that stores agent names in a JSON file."""

    def __init__(self, roster_path: Path):
        self._roster_path = roster_path
        self._agents: list[str] = []
        self.load()

    def load(self) -> None:
        """Load agent names from roster.json."""
        if self._roster_path.exists():
            try:
                with open(self._roster_path, 'r') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        self._agents = [str(name) for name in data]
            except Exception as exc:
                logger.warning(f"Failed to load roster.json: {exc}")
                self._agents = []
        else:
            self._agents = []
            self.save()

    def save(self) -> None:
        """Save agent names to roster.json with file locking."""
        max_retries = 5
        retry_delay = 0.1

        for attempt in range(max_retries):
            try:
                self._roster_path.parent.mkdir(parents=True, exist_ok=True)

                # Open file and acquire exclusive lock
                with open(self._roster_path, 'w') as f:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    try:
                        json.dump(self._agents, f, indent=2)
                        return
                    finally:
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)

            except BlockingIOError:
                # Lock is held by another process
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                    retry_delay *= 2  # Exponential backoff
                else:
                    logger.warning("Failed to acquire lock on roster.json after retries")
            except Exception as exc:
                logger.warning(f"Failed to save roster.json: {exc}")
                break

    def add_agent(self, agent_name: str) -> None:
        """Add an agent to the roster if not already present."""
        if agent_name not in self._agents:
            self._agents.append(agent_name)
            self.save()

    def find_agent(self, name: str) -> Optional[str]:
        """Return the stored name of the agent ``name`` refers to, however it is spelled."""
        # Older rosters can hold several spellings of one name, so an exact match goes first.
        if name in self._agents:
            return name
        slug = agent_slug(name)
        return next((stored for stored in self._agents if agent_slug(stored) == slug), None)

    def get_agents(self) -> list[str]:
        """Get list of all agent names."""
        return list(self._agents)

    def clear(self) -> None:
        """Clear the agent roster."""
        self._agents = []
        try:
            if self._roster_path.exists():
                self._roster_path.unlink()
            logger.info("Cleared agent roster")
        except Exception as exc:
            logger.warning(f"Failed to clear roster.json: {exc}")


_ROSTER_PATH = DATA_DIR / "execution_agents" / "roster.json"

_agent_roster = AgentRoster(_ROSTER_PATH)


def get_agent_roster() -> AgentRoster:
    """Get the singleton roster instance."""
    return _agent_roster
