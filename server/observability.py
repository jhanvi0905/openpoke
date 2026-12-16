"""Langfuse tracing helpers.

Every traced code path goes through ``traced_observation()``. When the Langfuse
keys are missing the client is created with ``tracing_enabled=False``, and when
it cannot be created at all a no-op stands in, so the app runs unchanged.

What we send: metrics, names, IDs (see ``trace_ids``) and error categories. The
single exception is the root of a user turn, whose input/output are the user's
chat message and the reply shown to them.

``OPENPOKE_TRACE_CONTENT=1`` is an explicit opt-in (default off, ignored when
``LANGFUSE_TRACING_ENVIRONMENT=production``) that also records prompts,
completions, tool arguments/results, replies built from agent results, and full
error text. It exists for building eval datasets and running LLM-as-a-judge on
generations and tools during development.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import threading
import uuid
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Union

from langfuse import Langfuse, propagate_attributes
from opentelemetry import context as otel_context
from opentelemetry import trace as otel_trace

from .config import DATA_DIR, get_settings
from .logging_config import logger

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SESSION_FILE = DATA_DIR / "langfuse_session_id.txt"

# Error text can quote provider responses or email content, so only these known,
# content-free messages reach a trace by default.
_SAFE_ERROR_RE = re.compile(
    r"^(OpenRouter request failed \(\d{3}\)|OpenRouter request failed|OpenRouter API key not configured"
    r"|LLM response did not include an assistant message|LLM did not return a final response"
    r"|Reached tool iteration limit|Email search orchestrator exceeded iteration limit"
    r"|Gmail not connected|Timeout$|Unknown tool|Unsupported tool|Missing required arguments"
    r"|Invalid JSON|invalid json|Invalid arguments format|decoded arguments were not an object"
    r"|unsupported argument type|Failed to parse tool arguments|Tool arguments must be an object"
    r"|(query|message_ids) parameter is required|message_ids must be provided as a list"
    r"|search_query must not be empty|trigger_id must be an integer|No event loop available"
    r"|Failed to execute|Email search failed|Tool failed"
    r"|LLM response contained an error|Tool reported no success)"
)


class _NoopObservation:
    """Stands in for an observation when no Langfuse client could be created."""

    def update(self, **_: Any) -> "_NoopObservation":
        return self


class _NoopLangfuse:
    """The few client methods the app uses, doing nothing."""

    @contextmanager
    def start_as_current_observation(self, **_: Any) -> Iterator[_NoopObservation]:
        yield _NoopObservation()

    def update_current_span(self, **_: Any) -> None:
        return None

    def create_score(self, **_: Any) -> None:
        return None

    def flush(self) -> None:
        return None


TracingClient = Union[Langfuse, _NoopLangfuse]

_client: Optional[TracingClient] = None
_client_lock = threading.Lock()
_session_lock = threading.Lock()

# Times each execution result was handed to the interaction agent. In-process
# only, and bounded so a long-running server does not accumulate old results.
_MAX_TRACKED_RESULTS = 1000
_dispatch_counts: "OrderedDict[str, int]" = OrderedDict()

# Per user turn (keyed by trace ID): work still running, and the worst outcome so
# far. Bounded like the counts above.
_OUTCOMES = ("completed", "timed_out", "failed")  # best to worst
_turns: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

# The helper (execution agent) running now; recorded on each of its LLM calls, searches included.
helper_labels: "ContextVar[Dict[str, Any]]" = ContextVar("helper_labels", default={})

_LANGFUSE_SCOPE = "langfuse-sdk"
_PLACEHOLDER_MARKERS = ("your_", "_here")


def get_langfuse() -> TracingClient:
    """Return the process-wide Langfuse client, creating it on first use."""

    global _client
    if _client is not None:
        return _client
    with _client_lock:
        if _client is None:
            _client = _create_client()
    return _client


def _keys_configured() -> bool:
    keys = [os.getenv("LANGFUSE_PUBLIC_KEY") or "", os.getenv("LANGFUSE_SECRET_KEY") or ""]
    # Values copied unchanged from .env.example are placeholders, not keys.
    return all(k.strip() and not any(m in k for m in _PLACEHOLDER_MARKERS) for k in keys)


def _create_client() -> TracingClient:
    has_keys = _keys_configured()
    if not has_keys:
        logger.warning(
            "Langfuse keys not set (LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY); tracing disabled"
        )
    try:
        client = Langfuse(tracing_enabled=has_keys, release=resolve_release())
    except Exception as exc:  # tracing must never break the app
        logger.warning(f"Langfuse init failed; tracing disabled: {exc}")
        return _NoopLangfuse()
    if has_keys and capture_content():
        logger.warning("OPENPOKE_TRACE_CONTENT is on: prompts and tool payloads are sent to Langfuse")
    return client


def resolve_release() -> Optional[str]:
    """Release tag for traces: ``LANGFUSE_RELEASE`` if set, else the git commit.

    Returning ``None`` lets the SDK fall back to its own env lookups
    (``LANGFUSE_RELEASE`` and common CI variables). A ``-dirty`` suffix marks
    runs from a working tree with uncommitted changes.
    """

    if os.getenv("LANGFUSE_RELEASE"):
        return None
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=_REPO_ROOT, capture_output=True, text=True, timeout=2, check=True,
        ).stdout.strip()
        if not sha:
            return None
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=_REPO_ROOT, capture_output=True, text=True, timeout=2,
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return None


def uncommitted_files() -> List[Path]:
    """Files a commit would not hold as they are now: changed tracked files, and untracked files git does not ignore."""

    status = subprocess.run(
        ["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"],
        cwd=_REPO_ROOT, capture_output=True, text=True, timeout=10, check=True,
    ).stdout
    entries, paths = iter(status.split("\0")), []
    for entry in entries:
        if entry:
            paths.append(Path(_REPO_ROOT) / entry[3:])
            if entry[0] in "RC":
                next(entries)  # the path it was renamed or copied from
    return paths


def capture_content() -> bool:
    """True when the opt-in content flag is on and we are not in production."""

    if not get_settings().trace_content:
        return False
    environment = (os.getenv("LANGFUSE_TRACING_ENVIRONMENT") or "").strip().lower()
    return environment not in {"production", "prod"}


def content_if_enabled(value: Any) -> Any:
    """Return ``value`` only when content capture is opted in, else ``None``."""

    return value if capture_content() else None


def error_fields(error: Any, level: str = "ERROR") -> Dict[str, str]:
    """``level``/``status_message`` for an observation, or ``{}`` when ``error`` is empty.

    Accepts an exception or an error string. Only the error's category is sent
    unless content capture is on; the full text is in the server log.
    """

    if not error:
        return {}
    text = str(error)
    if capture_content():
        return {"level": level, "status_message": text[:500] or type(error).__name__}
    known = _SAFE_ERROR_RE.match(text)
    if known:
        label = known.group(0)
    elif isinstance(error, BaseException):
        label = type(error).__name__
    else:
        label = "error (details in server log)"
    return {"level": level, "status_message": label}


def returned_error(result: Any) -> Any:
    """The failure a tool reported in its result instead of raising, if any.

    Gmail can answer ``successful: False`` without an error text.
    """

    if not isinstance(result, dict):
        return None
    return result.get("error") or ("Tool reported no success" if result.get("successful") is False else None)


@contextmanager
def tracing_only() -> Iterator[None]:
    """Run code that only serves the trace: if it fails, log that and carry on."""

    try:
        yield
    except Exception as exc:
        logger.warning(f"Tracing failed; carrying on without it: {type(exc).__name__}: {exc}")


class _SafeObservation:
    """An observation whose ``update`` cannot break the work it describes."""

    def __init__(self, observation: Any) -> None:
        self._observation = observation

    def update(self, **fields: Any) -> "_SafeObservation":
        with tracing_only():
            self._observation.update(**fields)
        return self

    def __getattr__(self, name: str) -> Any:
        return getattr(self._observation, name)


@contextmanager
def traced_observation(name: str, as_type: str = "span", **kwargs: Any) -> Iterator[Any]:
    """Open a Langfuse observation that records failures without leaking their text.

    Exceptions are re-raised after the span has closed: letting one pass through
    the span makes OpenTelemetry attach its full message and stack trace.
    A span that cannot be opened, updated or closed never stops the block.
    """

    failure: Optional[BaseException] = None
    observation: Any = _SafeObservation(_NoopObservation())
    span = ExitStack()
    with tracing_only():
        opened = span.enter_context(get_langfuse().start_as_current_observation(name=name, as_type=as_type, **kwargs))
        observation = _SafeObservation(opened)
    try:
        yield observation
    except BaseException as exc:
        failure = exc
        observation.update(**error_fields(exc))
    with tracing_only():
        span.close()
    if failure is not None:
        raise failure


def trace_labels(*tags: str, **metadata: str) -> Dict[str, Any]:
    """Tags and metadata for every span of a trace, always including the variant."""

    settings = get_settings()
    run = [f"{key}:{value}" for key, value in (("repeat", settings.repeat), ("seed", settings.seed)) if value]
    return {
        "tags": [*tags, f"variant:{settings.variant}", *run],
        "metadata": {**metadata, "variant": settings.variant},
    }


@contextmanager
def new_trace(name: str, *tags: str, metadata: Optional[Dict[str, str]] = None) -> Iterator[None]:
    """Start a separate, named trace in the current conversation's session."""

    with detached_trace_context(), propagate_attributes(
        session_id=get_session_id(), trace_name=name, **trace_labels(*tags, **(metadata or {}))
    ):
        yield


@contextmanager
def detached_trace_context() -> Iterator[None]:
    """Run the block with an empty OTel context, so anything traced inside it
    starts a new trace instead of joining (and inheriting the attributes of)
    the trace that happened to schedule it."""

    token = otel_context.attach(otel_context.Context())
    try:
        yield
    finally:
        otel_context.detach(token)


def has_active_trace() -> bool:
    """True when a *Langfuse* observation is active in the current context.

    Other OTel spans do not count: FastAPI (>=0.1xx) opens a ``fastapi.endpoint``
    span for every request, which Langfuse does not export. Treating that as an
    active trace would make user turns lose their trace name and session.
    """

    try:
        span = otel_trace.get_current_span()
        if not span.get_span_context().is_valid:
            return False
        scope = getattr(span, "instrumentation_scope", None)
        return getattr(scope, "name", None) == _LANGFUSE_SCOPE
    except Exception:  # pragma: no cover - defensive
        return False


def set_langfuse_client(client: Optional[TracingClient]) -> None:
    """Swap the client (tests use an in-memory exporter)."""

    global _client
    with _client_lock:
        _client = client


def flush_tracing() -> None:
    """Send buffered spans; safe to call when tracing is disabled."""

    if _client is None:
        return
    try:
        _client.flush()
    except Exception as exc:  # pragma: no cover - never break shutdown
        logger.warning(f"Langfuse flush failed: {exc}")


def get_session_id() -> str:
    """Return the current conversation's session ID, creating one if needed."""

    with _session_lock:
        try:
            existing = _SESSION_FILE.read_text(encoding="utf-8").strip()
            if existing:
                return existing
        except FileNotFoundError:
            pass
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(f"Failed to read Langfuse session ID: {exc}")
        return _write_session_id()


def rotate_session_id() -> str:
    """Start a new conversation session (called when chat history is cleared)."""

    with _session_lock:
        return _write_session_id()


def _write_session_id() -> str:
    session_id = str(uuid.uuid4())
    try:
        _SESSION_FILE.parent.mkdir(parents=True, exist_ok=True)
        _SESSION_FILE.write_text(session_id, encoding="utf-8")
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning(f"Failed to persist Langfuse session ID: {exc}")
    return session_id


def record_dispatch(result_ids: Iterable[str]) -> Dict[str, int]:
    """Count one more hand-over of each result; returns the updated counts."""

    ids = list(result_ids)
    for result_id in ids:
        _dispatch_counts[result_id] = _dispatch_counts.get(result_id, 0) + 1
        _dispatch_counts.move_to_end(result_id)
    while len(_dispatch_counts) > _MAX_TRACKED_RESULTS:
        _dispatch_counts.popitem(last=False)
    return dispatch_counts(ids)


def dispatch_counts(result_ids: Iterable[str]) -> Dict[str, int]:
    """How often each result has been handed to the interaction agent."""

    return {result_id: _dispatch_counts.get(result_id, 0) for result_id in result_ids}


def start_turn_work() -> Optional[str]:
    """Count one more assistant pass or agent as running for the current turn.

    Returns the turn ID (the trace ID) to hand to ``record_turn_outcome`` and
    ``end_turn_work``, or ``None`` outside a trace.
    """

    if not has_active_trace():
        return None
    turn_id = format(otel_trace.get_current_span().get_span_context().trace_id, "032x")
    turn = _turns.setdefault(turn_id, {"running": 0, "outcome": "completed"})
    turn["running"] += 1
    while len(_turns) > _MAX_TRACKED_RESULTS:
        _turns.popitem(last=False)
    return turn_id


def record_turn_outcome(turn_ids: Iterable[Optional[str]], outcome: str) -> None:
    """Note how a piece of work ended; each turn keeps its worst outcome."""

    for turn_id in turn_ids:
        turn = _turns.get(turn_id or "")
        if turn:
            turn["outcome"] = max(turn["outcome"], outcome, key=_OUTCOMES.index)


def end_turn_work(turn_ids: Iterable[Optional[str]]) -> None:
    """Count work as done, and score each turn that has nothing left running."""

    for turn_id in turn_ids:
        turn = _turns.get(turn_id or "")
        if not turn:
            continue
        turn["running"] -= 1
        if turn["running"] == 0:
            with tracing_only():
                get_langfuse().create_score(
                    name="turn_outcome",
                    value=turn["outcome"],
                    data_type="CATEGORICAL",
                    trace_id=turn_id,
                    score_id=f"{turn_id}:turn_outcome",  # a second write replaces the first
                )


@contextmanager
def assistant_pass(turn_ids: Optional[List[Optional[str]]]) -> Iterator[List[Optional[str]]]:
    """Track one assistant pass: over agent results from ``turn_ids``, or else its own turn.

    An agent counts as running until the pass that handles its result has ended.
    """

    turn_ids = turn_ids or [start_turn_work()]
    try:
        yield turn_ids
    except BaseException:
        record_turn_outcome(turn_ids, "failed")
        raise
    finally:
        end_turn_work(turn_ids)


def payload_sizes(arguments: Any, result: Any) -> Dict[str, int]:
    """Estimated size of a tool call's input and output: sizes only, never content."""

    return {
        "args_tokens_est": estimate_tokens(_to_json(arguments)),
        "result_tokens_est": estimate_tokens(_to_json(result)),
    }


def _to_json(value: Any) -> str:
    try:
        return json.dumps(value, default=str)
    except (TypeError, ValueError):
        return str(value)


def estimate_tokens(text: str) -> int:
    """Rough token estimate (chars / 4); no tokenizer exists for our models."""

    return (len(text) + 3) // 4 if text else 0


def prompt_version(prompt: str) -> str:
    """Short content hash of a system prompt, so edits change the version.

    Pass the template, not the filled-in prompt: a date or agent name inside the
    text would otherwise produce a new version without any edit.
    """

    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8]


def usage_from_response(response: Dict[str, Any]) -> Optional[Dict[str, int]]:
    """Map an OpenAI-style ``usage`` block to Langfuse's exclusive usage buckets.

    OpenAI-style counts are inclusive (``prompt_tokens`` contains cached tokens,
    ``completion_tokens`` contains reasoning tokens). Langfuse expects mutually
    exclusive buckets, so every ``*_tokens_details`` count is moved into its own
    ``input_*`` / ``output_*`` bucket and subtracted from ``input`` / ``output``.
    """

    usage = response.get("usage") if isinstance(response, dict) else None
    if not isinstance(usage, dict):
        return None
    details: Dict[str, int] = {}
    for total_key, bucket in (("prompt_tokens", "input"), ("completion_tokens", "output")):
        remaining = _as_int(usage.get(total_key))
        sub = usage.get(total_key.replace("_tokens", "_tokens_details")) or {}
        if isinstance(sub, dict):
            for key, value in sub.items():
                count = _as_int(value)
                if count <= 0:
                    continue
                name = key if key.endswith("_tokens") else f"{key}_tokens"
                # Cached input goes under the name Langfuse's own price lists use.
                details["cache_read_input_tokens" if key == "cached_tokens" else f"{bucket}_{name}"] = count
                remaining -= count
        details[bucket] = max(remaining, 0)
    return details


def cost_from_response(response: Dict[str, Any]) -> Optional[Dict[str, float]]:
    """The provider's own cost in USD, if it reports one (OpenRouter does)."""

    usage = response.get("usage") if isinstance(response, dict) else None
    cost = usage.get("cost") if isinstance(usage, dict) else None
    return {"total": float(cost)} if isinstance(cost, (int, float)) else None


def _as_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


__all__ = [
    "assistant_pass",
    "capture_content",
    "content_if_enabled",
    "cost_from_response",
    "detached_trace_context",
    "dispatch_counts",
    "error_fields",
    "estimate_tokens",
    "flush_tracing",
    "get_langfuse",
    "get_session_id",
    "has_active_trace",
    "helper_labels",
    "new_trace",
    "payload_sizes",
    "prompt_version",
    "record_dispatch",
    "record_turn_outcome",
    "resolve_release",
    "returned_error",
    "rotate_session_id",
    "set_langfuse_client",
    "start_turn_work",
    "trace_labels",
    "traced_observation",
    "tracing_only",
    "usage_from_response",
]
