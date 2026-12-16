"""Execution agent log management with structured XML-style tags."""

from __future__ import annotations

import re
import threading
from html import escape, unescape
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, NamedTuple, Optional

from ...config import DATA_DIR
from ...logging_config import logger
from ...utils.timezones import now_in_user_timezone


_EXECUTION_LOG_DIR = DATA_DIR / "execution_agents"


def agent_slug(name: str) -> str:
    """Convert agent name to filesystem-safe slug."""
    slug = "".join(ch.lower() if ch.isalnum() else "-" for ch in name.strip()).strip("-")
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug or "agent"


def _encode_payload(payload: str) -> str:
    """Encode payload for storage."""
    normalized = payload.replace("\r\n", "\n").replace("\r", "\n")
    collapsed = normalized.replace("\n", "\\n")
    return escape(collapsed, quote=False)


def _decode_payload(payload: str) -> str:
    """Decode payload from storage."""
    return unescape(payload).replace("\\n", "\n")


REQUEST, RUN, RESPONSE = "agent_request", "agent_run", "agent_response"


class LogEntry(NamedTuple):
    """One log line."""

    tag: str
    timestamp: str
    payload: str


def format_entries(entries: Iterable[LogEntry]) -> str:
    """Render (tag, timestamp, payload) entries as the transcript the agent reads."""
    parts: List[str] = []
    for tag, timestamp, payload in entries:
        escaped = escape(payload, quote=False)
        if timestamp:
            parts.append(f"<{tag} timestamp=\"{timestamp}\">{escaped}</{tag}>")
        else:
            parts.append(f"<{tag}>{escaped}</{tag}>")
    return "\n".join(parts)


class LogVersion(NamedTuple):
    """Identifies the content of an agent's log: it changes whenever the log is written to."""

    path: str
    modified_ns: int
    size: int


_ATTR_PATTERN = re.compile(r"(\w+)\s*=\s*\"([^\"]*)\"")


class ExecutionAgentLogStore:
    """Append-only journal for execution agents with XML-style tags."""

    def __init__(self, base_dir: Path):
        self._base_dir = base_dir
        self._locks: dict[str, threading.Lock] = {}
        self._global_lock = threading.Lock()
        self._ensure_directory()

    def _ensure_directory(self) -> None:
        try:
            self._base_dir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            logger.warning(f"Failed to create directory: {exc}")

    def _lock_for(self, agent_name: str) -> threading.Lock:
        """Get or create a lock for an agent."""
        slug = agent_slug(agent_name)
        with self._global_lock:
            if slug not in self._locks:
                self._locks[slug] = threading.Lock()
            return self._locks[slug]

    def _log_path(self, agent_name: str) -> Path:
        """Get log file path for an agent."""
        return self._base_dir / f"{agent_slug(agent_name)}.log"

    def version(self, agent_name: str) -> Optional[LogVersion]:
        """Identifies the current content of an agent's log, or None without a log."""
        path = self._log_path(agent_name)
        try:
            stat = path.stat()
        except OSError:
            return None
        return LogVersion(str(path), stat.st_mtime_ns, stat.st_size)

    def _append(self, agent_name: str, tag: str, payload: str) -> None:
        """Append an entry with the given tag."""
        encoded = _encode_payload(str(payload))
        timestamp = now_in_user_timezone("%Y-%m-%d %H:%M:%S")
        entry = f"<{tag} timestamp=\"{timestamp}\">{encoded}</{tag}>\n"

        with self._lock_for(agent_name):
            try:
                with self._log_path(agent_name).open("a", encoding="utf-8") as handle:
                    handle.write(entry)
            except Exception as exc:
                logger.error(f"Failed to append to log: {exc}")

    def _parse_line(self, line: str) -> Optional[LogEntry]:
        """Parse a single log line."""
        stripped = line.strip()
        if not (stripped.startswith("<") and "</" in stripped):
            return None

        open_end = stripped.find(">")
        close_start = stripped.rfind("</")
        close_end = stripped.rfind(">")

        if open_end == -1 or close_start == -1 or close_end == -1:
            return None

        open_tag_content = stripped[1:open_end]
        if " " in open_tag_content:
            tag, attr_string = open_tag_content.split(" ", 1)
        else:
            tag, attr_string = open_tag_content, ""

        closing_tag = stripped[close_start + 2 : close_end]
        if closing_tag != tag:
            return None

        attributes: Dict[str, str] = {
            match.group(1): match.group(2) for match in _ATTR_PATTERN.finditer(attr_string)
        }
        timestamp = attributes.get("timestamp", "")
        payload = _decode_payload(stripped[open_end + 1 : close_start])
        return LogEntry(tag, timestamp, payload)

    def record_request(self, agent_name: str, instructions: str) -> None:
        """Record an incoming request from the interaction agent."""
        self._append(agent_name, REQUEST, instructions)

    def record_run(self, agent_name: str, instructions: str) -> None:
        """Record that a run started, with what it was asked: routed and trigger runs alike."""
        self._append(agent_name, RUN, instructions)

    def count_requests(self, agent_name: str) -> int:
        """How many requests this agent's history file holds."""
        return sum(entry.tag == REQUEST for entry in self.iter_entries(agent_name))

    def record_action(self, agent_name: str, description: str) -> None:
        """Record an agent action (tool call)."""
        self._append(agent_name, "agent_action", description)

    def record_tool_response(self, agent_name: str, tool_name: str, response: str) -> None:
        """Record the response from a tool."""
        self._append(agent_name, "tool_response", f"{tool_name}: {response}")

    def record_agent_response(self, agent_name: str, response: str) -> None:
        """Record the agent's final response."""
        self._append(agent_name, RESPONSE, response)

    def iter_entries(self, agent_name: str) -> Iterator[LogEntry]:
        """Iterate over all log entries for an agent."""
        path = self._log_path(agent_name)
        with self._lock_for(agent_name):
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except FileNotFoundError:
                lines = []
            except Exception as exc:
                logger.error(f"Failed to read log: {exc}")
                lines = []

        for line in lines:
            parsed = self._parse_line(line)
            if parsed is not None:
                yield parsed

    def load_transcript(self, agent_name: str) -> str:
        """Load the full transcript for inclusion in system prompt."""
        return format_entries(self.iter_entries(agent_name))

    def load_turns(self, agent_name: str) -> List[List[LogEntry]]:
        """The agent's past runs, one turn each, oldest first.

        Each run logs a run line as it starts, naming its request, so a turn runs
        from one run line to the next, even if the run timed out with no answer.
        Requests are logged when dispatched, so after the first run line they are
        skipped: the run line already names them, or they have not run yet.
        Logs from before run lines existed are split at requests and answers, and
        a request with nothing after it there has not run yet, so it is skipped.
        """
        turns: List[List[LogEntry]] = []
        has_run_lines = False
        for entry in self.iter_entries(agent_name):
            if entry.tag == RUN:
                has_run_lines = True
                turns.append([entry])
            elif has_run_lines:
                if entry.tag != REQUEST:
                    turns[-1].append(entry)
            elif not turns or entry.tag == REQUEST or turns[-1][-1].tag == RESPONSE:
                turns.append([entry])
            else:
                turns[-1].append(entry)
        return [turn for turn in turns if [entry.tag for entry in turn] != [REQUEST]]

    def load_recent(self, agent_name: str, limit: int = 10) -> List[LogEntry]:
        """Load recent log entries."""
        entries = list(self.iter_entries(agent_name))
        return entries[-limit:] if entries else []

    def list_agents(self) -> list[str]:
        """List all agents with logs."""
        try:
            return sorted(path.stem for path in self._base_dir.glob("*.log"))
        except Exception as exc:
            logger.error(f"Failed to list agents: {exc}")
            return []

    def clear_all(self) -> None:
        """Clear all execution agent logs."""
        try:
            for log_file in self._base_dir.glob("*.log"):
                log_file.unlink()
            logger.info("Cleared all execution agent logs")
        except Exception as exc:
            logger.error(f"Failed to clear execution logs: {exc}")


_execution_agent_logs = ExecutionAgentLogStore(_EXECUTION_LOG_DIR)


def get_execution_agent_logs() -> ExecutionAgentLogStore:
    """Get the singleton log store instance."""
    return _execution_agent_logs
