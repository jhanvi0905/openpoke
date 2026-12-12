"""Find identifiers in agent data and make them safe to put on a trace.

Gmail thread/message IDs and participant addresses are replaced by a keyed hash.
The key is generated once per install and stays in the data directory, so the
same thread or person gets the same value in every turn (traces still join) but
the value cannot be reversed or matched from outside. Trigger and draft IDs only
mean something inside this app and the user's mailbox, so they stay readable.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import threading
from typing import Any, Callable, Dict, Iterable, List, Optional

from .config import DATA_DIR
from .logging_config import logger

_KEY_FILE = DATA_DIR / "trace_hash_key"
_key: Optional[bytes] = None
_key_lock = threading.Lock()

MAX_IDS = 20
_MAX_DEPTH = 8

THREAD_KEYS = ("thread_id", "threadId")
ADDRESS_KEYS = (
    "recipient_email", "extra_recipients", "recipient", "sender", "to", "from", "cc", "bcc",
    "query", "search_query",  # e.g. "from:sam@example.com"
)

# Gmail thread IDs are 16 hex chars; trigger IDs appear as "Trigger ID: 12"
# (trigger scheduler) or "trigger_id=12" (trigger tool results).
_THREAD_ID_RE = re.compile(r"\b[0-9a-f]{16}\b")
_TRIGGER_ID_RE = re.compile(r"trigger[ _]id\s*[:=]?\s*(\d+)", re.IGNORECASE)
_DRAFT_ID_RE = re.compile(r"draft[ _]id\W{0,3}[:=]?\W{0,3}(r?-?\d{4,})", re.IGNORECASE)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+'-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")


def hash_thread_id(value: Any) -> Optional[str]:
    """Stable per-install pseudonym for a Gmail thread ID."""

    return _pseudonym("thr", str(value)) if value else None


def hash_message_id(value: Any) -> Optional[str]:
    """Pseudonym for a message ID (Gmail reuses the first message's ID as the thread ID)."""

    return _pseudonym("msg", str(value)) if value else None


def hash_address(value: str) -> str:
    """Pseudonym for an email address, ignoring case."""

    return _pseudonym("adr", value.strip().lower())


def ids_in_text(text: str) -> Dict[str, List[str]]:
    """Identifiers mentioned in free text such as agent instructions."""

    text = text or ""
    return {
        "thread_ids": _unique(hash_thread_id(v) for v in _THREAD_ID_RE.findall(text)),
        "trigger_ids": _unique(_TRIGGER_ID_RE.findall(text)),
        "draft_ids": _unique(_DRAFT_ID_RE.findall(text)),
        "participants": _unique(hash_address(v) for v in _EMAIL_RE.findall(text)),
    }


def thread_ids_in(value: Any) -> List[str]:
    return _unique(hash_thread_id(v) for v in _values_under(value, THREAD_KEYS))


def participants_in(value: Any) -> List[str]:
    """Hashed addresses from sender/recipient fields and search queries, not body text."""

    found: List[str] = []
    for item in _values_under(value, ADDRESS_KEYS):
        found.extend(hash_address(address) for address in _EMAIL_RE.findall(item))
    return _unique(found)


def trigger_ids_in(value: Any, *, trigger_tool: bool = False) -> List[str]:
    """Trigger IDs; trigger tools also return them as a plain ``id``."""

    return _unique(_values_under(value, ("trigger_id", "id") if trigger_tool else ("trigger_id",)))


def draft_ids_in(value: Any) -> List[str]:
    """Draft IDs, including Gmail's draft resource shape ``{"id": ..., "message": {...}}``."""

    found = _values_under(value, ("draft_id", "draftId"))

    def visit(node: Dict[str, Any]) -> None:
        if isinstance(node.get("message"), dict) and node.get("id"):
            found.append(str(node["id"]))

    _walk(value, visit)
    return _unique(found)


def _pseudonym(prefix: str, value: str) -> str:
    digest = hmac.new(_hash_key(), f"{prefix}:{value}".encode("utf-8"), hashlib.sha256)
    return f"{prefix}_{digest.hexdigest()[:16]}"


def _hash_key() -> bytes:
    global _key
    if _key is None:
        with _key_lock:
            if _key is None:
                _key = _load_or_create_key()
    return _key


def _load_or_create_key() -> bytes:
    try:
        if _KEY_FILE.exists():
            stored = _KEY_FILE.read_text(encoding="utf-8").strip()
            if stored:
                return stored.encode("utf-8")
        key = secrets.token_hex(32)
        _KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(_KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(key)
        return key.encode("utf-8")
    except Exception as exc:
        logger.warning(f"Trace hash key not persisted; hashed IDs will not join after a restart: {exc}")
        return secrets.token_hex(32).encode("utf-8")


def _walk(node: Any, visit: Callable[[Dict[str, Any]], None], depth: int = 0) -> None:
    if depth > _MAX_DEPTH:
        return
    if isinstance(node, dict):
        visit(node)
        for item in node.values():
            _walk(item, visit, depth + 1)
    elif isinstance(node, (list, tuple)):
        for item in node:
            _walk(item, visit, depth + 1)


def _values_under(value: Any, keys: Iterable[str]) -> List[str]:
    """Collect scalar values (or lists of them) stored under any of ``keys``."""

    wanted = set(keys)
    found: List[str] = []

    def visit(node: Dict[str, Any]) -> None:
        for key, item in node.items():
            if key not in wanted:
                continue
            for entry in item if isinstance(item, (list, tuple)) else [item]:
                if isinstance(entry, (str, int)) and str(entry):
                    found.append(str(entry))

    _walk(value, visit)
    return found


def _unique(values: Iterable[Optional[str]]) -> List[str]:
    return list(dict.fromkeys(v for v in values if v))[:MAX_IDS]


__all__ = [
    "draft_ids_in",
    "hash_address",
    "hash_message_id",
    "hash_thread_id",
    "ids_in_text",
    "participants_in",
    "thread_ids_in",
    "trigger_ids_in",
]
