"""Tracing contract: the span names and attributes we promised to record.

Runs the real interaction -> execution -> delivery flow against a scripted
fake LLM and an in-memory span exporter. No network, no real data files.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any, Dict, List

import pytest
from langfuse import Langfuse
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from server import observability, trace_ids
from server.config import get_settings
from server.openrouter_client import client as llm_client
from server.services.conversation.log import get_conversation_log
from server.services.conversation.summarization import working_memory_log as working_memory_module
from server.services.conversation.summarization.working_memory_log import WorkingMemoryLog
from server.services.execution.log_store import get_execution_agent_logs
from server.services.execution.roster import find_similar_name, get_agent_roster

THREAD_ID = "18c2f0a1b2c3d4e5"
META = "langfuse.observation.metadata."


@pytest.fixture()
def exporter(tmp_path, monkeypatch):
    span_exporter = InMemorySpanExporter()
    client = Langfuse(
        public_key=f"pk-lf-test-{uuid.uuid4()}",  # SDK caches resources per key
        secret_key="sk-lf-test",
        base_url="http://127.0.0.1:9",
        span_exporter=span_exporter,
    )
    # Scores go out over HTTP, not through the exporter, so keep them here instead.
    client.scores = []
    monkeypatch.setattr(client, "create_score", lambda **score: client.scores.append(score))
    observability.set_langfuse_client(client)

    # Keep every store out of the real server/data directory.
    monkeypatch.setattr(observability, "_SESSION_FILE", tmp_path / "session.txt")
    roster = get_agent_roster()
    monkeypatch.setattr(roster, "_roster_path", tmp_path / "roster.json")
    monkeypatch.setattr(roster, "_agents", [])
    monkeypatch.setattr(get_execution_agent_logs(), "_base_dir", tmp_path / "exec")
    get_execution_agent_logs()._ensure_directory()
    conversation = get_conversation_log()
    monkeypatch.setattr(conversation, "_path", tmp_path / "conversation.log")
    working_memory = WorkingMemoryLog(tmp_path / "working_memory.log")
    monkeypatch.setattr(conversation, "_working_memory_log", working_memory)
    monkeypatch.setattr(working_memory_module, "_working_memory_log", working_memory)

    settings = get_settings()
    monkeypatch.setattr(settings, "openrouter_api_key", "test-key")
    monkeypatch.setattr(settings, "trace_content", False)

    yield span_exporter, client
    observability.set_langfuse_client(None)


def _tool_call(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": "",
                    "tool_calls": [
                        {"id": f"call_{name}", "function": {"name": name, "arguments": json.dumps(arguments)}}
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 120, "completion_tokens": 12},
    }


def _final(text: str) -> Dict[str, Any]:
    return {
        "choices": [{"finish_reason": "stop", "message": {"content": text}}],
        "usage": {"prompt_tokens": 150, "completion_tokens": 8},
    }


async def _fake_llm(*, messages: List[Dict[str, Any]], tools, **_: Any) -> Dict[str, Any]:
    tool_names = {t["function"]["name"] for t in tools or []}
    last_role = messages[-1]["role"]
    if "send_message_to_agent" in tool_names:  # interaction agent
        if last_role == "tool":
            return _final("")
        if "<new_agent_message>" in messages[0]["content"]:
            return _tool_call("send_message_to_user", {"message": "Replied to the invoice email."})
        return _tool_call(
            "send_message_to_agent",
            {
                "agent_name": "Invoice Email",
                "instructions": f"Reply to thread {THREAD_ID}. Trigger ID: 7",
            },
        )
    # execution agent
    if last_role == "tool":
        return _final("Reply sent.")
    return _tool_call("gmail_reply_to_thread", {"thread_id": THREAD_ID, "recipient_email": "a@b.c", "message_body": "ok"})


async def _drain() -> None:
    current = asyncio.current_task()
    for _ in range(50):
        pending = [t for t in asyncio.all_tasks() if t is not current and not t.done()]
        if not pending:
            return
        await asyncio.gather(*pending, return_exceptions=True)


def _by_name(spans) -> Dict[str, List[Any]]:
    grouped: Dict[str, List[Any]] = {}
    for span in spans:
        grouped.setdefault(span.name, []).append(span)
    return grouped


def _meta(span, key: str) -> Any:
    raw = span.attributes.get(META + key)
    try:
        return json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return raw


def test_full_turn_records_promised_attributes(exporter, monkeypatch):
    span_exporter, client = exporter
    from server.agents.execution_agent import runtime as exec_runtime
    from server.agents.interaction_agent.runtime import InteractionAgentRuntime

    monkeypatch.setattr(llm_client, "_post_chat_completion", _fake_llm)
    monkeypatch.setattr(
        exec_runtime,
        "get_tool_registry",
        lambda agent_name: {"gmail_reply_to_thread": lambda **kw: {"thread_id": kw["thread_id"], "sent": True}},
    )
    get_agent_roster().add_agent("invoice emails!")  # near-duplicate of the chosen name

    async def scenario():
        result = await InteractionAgentRuntime().execute("reply to the invoice")
        await _drain()
        return result

    assert asyncio.run(scenario()).success
    client.flush()
    spans = _by_name(span_exporter.get_finished_spans())

    # Interaction span (user turn)
    user_turn = next(s for s in spans["interaction.turn"] if _meta(s, "trigger") == "user")
    assert _meta(user_turn, "roster_size") == 1
    assert _meta(user_turn, "roster_names_shown") == ["invoice emails!"]
    assert _meta(user_turn, "roster_tokens_est") > 0
    assert _meta(user_turn, "prompt_tokens_est") > 0
    assert len(_meta(user_turn, "prompt_version")) == 8
    assert user_turn.attributes.get("langfuse.version") == _meta(user_turn, "prompt_version")
    assert _meta(user_turn, "flag_possible_duplicate") is True
    dispatch = _meta(user_turn, "dispatches")[0]
    assert dispatch["requested_name"] == "Invoice Email"
    assert dispatch["similar_existing_name"] == "invoice emails!"
    thread_hash = trace_ids.hash_thread_id(THREAD_ID)
    assert dispatch["ids_passed"] == {
        "thread_ids": [thread_hash], "trigger_ids": ["7"], "draft_ids": [], "participants": [],
    }
    assert dispatch["roster_position"] is None  # new agent
    assert dispatch["tool_call_id"] == "call_send_message_to_agent"
    assert user_turn.attributes.get("session.id")

    # Generation spans carry model + usage
    generation = spans["llm.interaction"][0]
    assert generation.attributes.get("langfuse.observation.type") == "generation"
    assert json.loads(generation.attributes["langfuse.observation.output"])["tool_calls_requested"] == [
        "send_message_to_agent"
    ]
    usage = json.loads(generation.attributes["langfuse.observation.usage_details"])
    assert usage == {"input": 120, "output": 12}
    # Prompt version is on every generation, so evals/dashboards can filter on it.
    assert generation.attributes.get("langfuse.version") == _meta(user_turn, "prompt_version")
    # Default privacy: no prompt on generations.
    assert "langfuse.observation.input" not in generation.attributes
    assert _meta(user_turn, "llm_calls") == 2

    # Routing span: the decision, with the agent's run nested under it
    route = spans["route.send_message_to_agent"][0]
    assert route.parent.span_id == user_turn.context.span_id
    assert _meta(route, "requested_name") == _meta(route, "resolved_agent") == "Invoice Email"
    assert _meta(route, "decision") == "create"
    assert _meta(route, "roster_size") == _meta(route, "roster_rendered") == 1
    assert _meta(route, "roster_chars") == len('<agent name="invoice emails!" />')
    assert _meta(route, "dispatch_index_in_turn") == 1
    assert _meta(route, "rejected_by_cap") is False
    assert _meta(route, "similar_existing_name") == "invoice emails!"

    # Execution span
    execution = spans["execution.run"][0]
    assert execution.parent.span_id == route.context.span_id
    assert _meta(execution, "tool_call_id") == "call_send_message_to_agent"
    assert _meta(execution, "timeout_s") == 90
    assert _meta(execution, "timed_out") is False
    assert _meta(execution, "run_time_s") >= 0
    assert _meta(execution, "agent_slug") == "invoice-email"
    assert _meta(execution, "is_new_agent") is True
    assert _meta(execution, "prior_requests") == 0
    assert _meta(execution, "history_chars") == 0  # the request is the message, not history
    assert _meta(execution, "queue_wait_ms") >= 0
    assert _meta(execution, "success") is True
    assert _meta(execution, "result_id")
    assert _meta(execution, "iterations") == 2
    assert "langfuse.observation.input" not in execution.attributes
    plan = spans["llm.execution"][0]
    assert plan.attributes.get("langfuse.version") == execution.attributes.get("langfuse.version")

    # Gmail tool call with its thread_id
    gmail = spans["gmail_reply_to_thread"][0]
    assert gmail.parent.span_id == execution.context.span_id
    assert gmail.attributes.get("langfuse.observation.type") == "tool"
    assert _meta(gmail, "thread_ids_in_args") == [thread_hash]
    assert _meta(gmail, "participants") == [trace_ids.hash_address("a@b.c")]
    assert _meta(gmail, "status") == "success"
    assert _meta(gmail, "result_tokens_est") > 0
    assert _meta(gmail, "args_tokens_est") > 0
    # The tool observation can be matched to the generation that requested it.
    assert _meta(gmail, "tool_call_id") == "call_gmail_reply_to_thread"
    assert json.loads(plan.attributes["langfuse.observation.output"])["tool_call_ids"] == [
        "call_gmail_reply_to_thread"
    ]
    assert "langfuse.observation.input" not in gmail.attributes
    assert "langfuse.observation.output" not in gmail.attributes

    # Delivery span + the agent-result interaction run under it
    delivery = spans["deliver-results"][0]
    assert _meta(delivery, "result_ids") == [_meta(execution, "result_id")]
    assert _meta(delivery, "times_dispatched") == {_meta(execution, "result_id"): 1}
    agent_turn = next(s for s in spans["interaction.turn"] if _meta(s, "trigger") == "agent")
    assert agent_turn.parent.span_id == delivery.context.span_id
    assert _meta(agent_turn, "user_messages_sent") == 1
    reply_tool = spans["send_message_to_user"][0]
    assert reply_tool.parent.span_id == agent_turn.context.span_id
    assert reply_tool.attributes.get("langfuse.observation.type") == "tool"
    # Agent results, and replies written from them, stay off the trace.
    assert "langfuse.observation.input" not in agent_turn.attributes
    assert "langfuse.observation.output" not in agent_turn.attributes
    assert _meta(reply_tool, "args_tokens_est") > 0 and _meta(reply_tool, "result_tokens_est") > 0
    exported = " ".join(str(dict(s.attributes)) for s in span_exporter.get_finished_spans())
    assert THREAD_ID not in exported and "a@b.c" not in exported
    assert "Replied to the invoice email" not in exported


def test_timeout_is_recorded_as_error(exporter, monkeypatch):
    span_exporter, client = exporter
    from server.agents.execution_agent import runtime as exec_runtime
    from server.agents.execution_agent.batch_manager import ExecutionBatchManager

    async def slow_llm(**_: Any):
        await asyncio.sleep(5)

    monkeypatch.setattr(llm_client, "_post_chat_completion", slow_llm)
    monkeypatch.setattr(exec_runtime, "get_tool_registry", lambda agent_name: {})
    manager = ExecutionBatchManager(timeout_seconds=0.1)
    monkeypatch.setattr(manager, "_dispatch_to_interaction_agent", lambda *a, **k: asyncio.sleep(0))

    result = asyncio.run(manager.execute_agent("Slow Agent", "do it"))
    client.flush()

    assert result.error == "Timeout"
    execution = _by_name(span_exporter.get_finished_spans())["execution.run"][0]
    assert _meta(execution, "timed_out") is True
    assert execution.attributes.get("langfuse.observation.level") == "ERROR"


def test_helpers():
    assert find_similar_name("Email to Sam", ["email to sam"]) == "email to sam"
    assert find_similar_name("Budget", ["Weather"]) is None
    found = trace_ids.ids_in_text("trigger_id=12 and Trigger ID: 3, draft_id: r-98765 to Sam@X.com")
    assert found["trigger_ids"] == ["12", "3"] and found["draft_ids"] == ["r-98765"]
    assert trace_ids.participants_in({"search_query": "from:sam@x.com"}) == found["participants"]
    assert trace_ids.participants_in({"body": "cc sam@x.com"}) == []
    assert found["participants"] == [trace_ids.hash_address("sam@x.com")]  # case-insensitive
    assert observability.usage_from_response(
        {"usage": {"prompt_tokens": 10, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 4}}}
    ) == {"input": 6, "output": 2, "cache_read_input_tokens": 4}
    assert observability.usage_from_response({}) is None
    # Reasoning tokens get their own exclusive bucket (OpenAI counts are inclusive).
    assert observability.usage_from_response(
        {
            "usage": {
                "prompt_tokens": 11,
                "completion_tokens": 258,
                "completion_tokens_details": {"reasoning_tokens": 248},
                "prompt_tokens_details": {"cached_tokens": 0},
            }
        }
    ) == {"input": 11, "output": 10, "output_reasoning_tokens": 248}


def test_trigger_run_is_its_own_trace(exporter, monkeypatch):
    span_exporter, client = exporter
    from server.agents.execution_agent import runtime as exec_runtime
    from server.services.trigger_scheduler import TriggerScheduler
    from server.services.triggers.models import TriggerRecord

    async def quick_llm(**_: Any):
        return _final("Reminder delivered.")

    class _FakeService:
        def schedule_next_occurrence(self, *a, **k): pass
        def record_failure(self, *a, **k): pass
        def clear_next_fire(self, *a, **k): pass

    monkeypatch.setattr(llm_client, "_post_chat_completion", quick_llm)
    monkeypatch.setattr(exec_runtime, "get_tool_registry", lambda agent_name: {})
    scheduler = TriggerScheduler()
    scheduler._service = _FakeService()
    trigger = TriggerRecord(
        id=42, agent_name="Reminder", payload="ping", next_trigger="2026-12-11T18:00:00Z",
        status="active", created_at="x", updated_at="x",
    )

    async def scenario():
        await scheduler._execute_trigger(trigger)
        await _drain()

    asyncio.run(scenario())
    client.flush()
    spans = _by_name(span_exporter.get_finished_spans())

    root = spans["trigger-run"][0]
    assert root.parent is None
    assert root.attributes.get("langfuse.observation.type") == "chain"
    assert json.loads(root.attributes["langfuse.observation.input"])["trigger_id"] == 42
    assert json.loads(root.attributes["langfuse.observation.output"])["success"] is True
    assert "trigger" in root.attributes.get("langfuse.trace.tags", ())
    execution = spans["execution.run"][0]
    assert execution.parent.span_id == root.context.span_id
    assert _meta(execution, "origin") == "trigger"
    assert _meta(execution, "is_new_agent") is False and _meta(execution, "prior_requests") == 0
    assert _meta(execution, "trigger_id") == 42
    assert not any("ping" in str(v) for v in root.attributes.values())  # trigger text stays off the trace


def _run_user_turn(text: str = "hi") -> None:
    from server.agents.interaction_agent.runtime import InteractionAgentRuntime

    async def scenario():
        await InteractionAgentRuntime().execute(text)
        await _drain()

    asyncio.run(scenario())


def test_content_capture_is_opt_in(exporter, monkeypatch):
    span_exporter, client = exporter
    from server.agents.execution_agent import runtime as exec_runtime

    monkeypatch.setattr(llm_client, "_post_chat_completion", _fake_llm)
    monkeypatch.setattr(
        exec_runtime,
        "get_tool_registry",
        lambda agent_name: {"gmail_reply_to_thread": lambda **kw: {"thread_id": kw["thread_id"], "sent": True}},
    )
    monkeypatch.setattr(get_settings(), "trace_content", True)
    monkeypatch.setenv("LANGFUSE_TRACING_ENVIRONMENT", "development")
    _run_user_turn("reply to the invoice")
    client.flush()
    spans = _by_name(span_exporter.get_finished_spans())

    generation = spans["llm.interaction"][0]
    sent = json.loads(generation.attributes["langfuse.observation.input"])
    assert sent[0]["role"] == "system" and "reply to the invoice" in sent[1]["content"]
    gmail = spans["gmail_reply_to_thread"][0]
    assert json.loads(gmail.attributes["langfuse.observation.input"])["thread_id"] == THREAD_ID
    assert json.loads(gmail.attributes["langfuse.observation.output"])["sent"] is True
    execution = spans["execution.run"][0]
    assert THREAD_ID in execution.attributes["langfuse.observation.input"]

    # Production always wins over the flag.
    monkeypatch.setenv("LANGFUSE_TRACING_ENVIRONMENT", "production")
    assert observability.capture_content() is False


def test_summarization_gets_its_own_trace(exporter, monkeypatch):
    span_exporter, client = exporter
    settings = get_settings()
    monkeypatch.setattr(settings, "conversation_summary_threshold", 2)
    monkeypatch.setattr(settings, "conversation_summary_tail_size", 0)

    async def llm(*, messages, tools, **_: Any):
        if not tools:  # summarizer
            return _final("summary of the chat")
        if messages[-1]["role"] == "tool":
            return _final("")
        return _tool_call("send_message_to_user", {"message": "hello"})

    monkeypatch.setattr(llm_client, "_post_chat_completion", llm)
    _run_user_turn()
    client.flush()
    spans = _by_name(span_exporter.get_finished_spans())

    user_turn = spans["interaction.turn"][0]
    summary_gen = spans["llm.summarizer"][0]
    root = spans["update-working-memory"][0]
    assert summary_gen.context.trace_id != user_turn.context.trace_id
    assert summary_gen.parent.span_id == root.context.span_id
    assert root.parent is None
    assert root.attributes.get("langfuse.trace.name") == "summarize-conversation"
    assert "background" in root.attributes.get("langfuse.trace.tags", ())
    assert "user-turn" not in root.attributes.get("langfuse.trace.tags", ())
    assert root.attributes.get("session.id") == user_turn.attributes.get("session.id")


def test_nested_execute_keeps_callers_trace(exporter, monkeypatch):
    """Inside a dataset-experiment task the caller owns trace name and session."""

    span_exporter, client = exporter
    from server.agents.interaction_agent.runtime import InteractionAgentRuntime

    async def llm(*, messages, **_: Any):
        return _final("hello")

    monkeypatch.setattr(llm_client, "_post_chat_completion", llm)

    async def scenario():
        with client.start_as_current_observation(name="experiment-item-task"):
            await InteractionAgentRuntime().execute("hi")
        await _drain()

    asyncio.run(scenario())
    client.flush()
    turn = _by_name(span_exporter.get_finished_spans())["interaction.turn"][0]
    assert turn.attributes.get("langfuse.trace.name") != "user-turn"
    assert not turn.attributes.get("session.id")
    assert "user-turn" in turn.attributes.get("langfuse.trace.tags", ())


def test_orphan_agent_message_gets_named_trace(exporter, monkeypatch):
    span_exporter, client = exporter
    from server.agents.interaction_agent.runtime import InteractionAgentRuntime

    async def llm(*, messages, **_: Any):
        return _final("")

    monkeypatch.setattr(llm_client, "_post_chat_completion", llm)
    asyncio.run(InteractionAgentRuntime().handle_agent_message("status"))
    client.flush()
    turn = _by_name(span_exporter.get_finished_spans())["interaction.turn"][0]
    assert turn.attributes.get("langfuse.trace.name") == "agent-message"
    assert turn.attributes.get("session.id")


def test_email_check_is_one_trace(exporter, monkeypatch):
    span_exporter, client = exporter
    from datetime import datetime, timezone
    from server.services.gmail import importance_watcher
    from server.services.gmail.processing import ProcessedEmail

    async def llm(*, messages, **_: Any):
        return _tool_call("mark_email_importance", {"important": True, "summary": "x"})

    async def no_dispatch(self, summary):
        return None

    monkeypatch.setattr(llm_client, "_post_chat_completion", llm)
    monkeypatch.setattr(importance_watcher.ImportantEmailWatcher, "_dispatch_summary", no_dispatch)
    email = ProcessedEmail(
        id="m1", thread_id=THREAD_ID, query="q", subject="secret subject", sender="s", recipient="r",
        timestamp=datetime.now(timezone.utc), label_ids=[], clean_text="secret body",
        has_attachments=False, attachment_count=0, attachment_filenames=[],
    )
    watcher = importance_watcher.ImportantEmailWatcher.__new__(importance_watcher.ImportantEmailWatcher)
    asyncio.run(watcher._check_email(email))
    client.flush()
    spans = _by_name(span_exporter.get_finished_spans())
    root = spans["check-email-importance"][0]
    generation = spans["llm.classifier"][0]
    assert root.parent is None and generation.parent.span_id == root.context.span_id
    assert root.attributes.get("langfuse.trace.name") == "email-importance-check"
    assert _meta(root, "thread_id") == trace_ids.hash_thread_id(THREAD_ID)
    assert not any("secret" in str(v) for s in (root, generation) for v in s.attributes.values())


def test_fetch_emails_retriever(exporter, monkeypatch):
    span_exporter, client = exporter
    from server.agents.execution_agent.tasks.search_email import tool as search_tool

    from datetime import datetime, timezone
    from server.services.gmail.processing import ProcessedEmail

    def _email(i):
        return ProcessedEmail(
            id=f"m{i}", thread_id=THREAD_ID, query="q", subject="s", sender="a", recipient="b",
            timestamp=datetime.now(timezone.utc), label_ids=[], clean_text="t",
            has_attachments=False, attachment_count=0, attachment_filenames=[],
        )

    monkeypatch.setattr(search_tool, "execute_gmail_tool", lambda *a, **k: {"raw": True})
    monkeypatch.setattr(
        search_tool, "parse_gmail_fetch_response", lambda raw, **k: ([_email(1), _email(2)], "tok")
    )
    monkeypatch.setattr(search_tool._LOG_STORE, "record_action", lambda *a, **k: None)

    result = asyncio.run(
        search_tool._perform_search(
            arguments={"query": "from:boss"}, queries=[], emails={}, composio_user_id="u"
        )
    )
    client.flush()
    assert result.result_count == 2
    fetch = _by_name(span_exporter.get_finished_spans())["fetch-emails"][0]
    assert fetch.attributes.get("langfuse.observation.type") == "retriever"
    assert _meta(fetch, "result_count") == 2
    assert _meta(fetch, "has_next_page") is True
    assert _meta(fetch, "thread_ids") == [trace_ids.hash_thread_id(THREAD_ID)]
    assert "from:boss" not in str(dict(fetch.attributes))


def test_truncated_completion_is_a_warning(exporter, monkeypatch):
    span_exporter, client = exporter

    async def llm(**_: Any):
        return {"choices": [{"finish_reason": "length", "message": {"content": "x"}}], "usage": {}}

    monkeypatch.setattr(llm_client, "_post_chat_completion", llm)
    asyncio.run(llm_client.request_chat_completion(model="m", messages=[], system="sys"))
    client.flush()
    generation = span_exporter.get_finished_spans()[0]
    assert generation.attributes.get("langfuse.observation.level") == "WARNING"
    assert generation.attributes.get("langfuse.version") == observability.prompt_version("sys")


def test_client_setup(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-your_public_key_here")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-your_secret_key_here")
    assert observability._keys_configured() is False
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-abc")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-def")
    assert observability._keys_configured() is True
    monkeypatch.setenv("LANGFUSE_RELEASE", "v1")
    assert observability.resolve_release() is None  # SDK reads LANGFUSE_RELEASE itself


def test_user_turn_ignores_foreign_request_span(exporter, monkeypatch):
    """FastAPI opens its own OTel span per request; the user turn must still be a
    named root trace in the conversation session (regression: live trace had
    no trace name / session)."""

    span_exporter, client = exporter
    from opentelemetry.sdk.trace import TracerProvider
    from server.agents.interaction_agent.runtime import InteractionAgentRuntime

    async def llm(*, messages, **_: Any):
        return _final("hello")

    monkeypatch.setattr(llm_client, "_post_chat_completion", llm)
    foreign = TracerProvider().get_tracer("fastapi")

    async def scenario():
        with foreign.start_as_current_span("fastapi.endpoint"):
            assert observability.has_active_trace() is False
            await InteractionAgentRuntime().execute("hi")
        await _drain()

    asyncio.run(scenario())
    client.flush()
    turn = _by_name(span_exporter.get_finished_spans())["interaction.turn"][0]
    assert turn.parent is None
    assert turn.attributes.get("langfuse.trace.name") == "user-turn"
    assert turn.attributes.get("session.id")


SECRET = "OTP 991823 for jane@corp.com"


def _all_exported(span_exporter) -> str:
    """Everything a span would carry to Langfuse, including exception events."""

    parts = []
    for span in span_exporter.get_finished_spans():
        parts.append(str(dict(span.attributes)))
        parts.append(str(span.status.description))
        parts.extend(str(dict(event.attributes or {})) for event in span.events)
    return " ".join(parts)


def test_error_text_stays_off_the_trace(exporter, monkeypatch):
    span_exporter, client = exporter

    async def llm(**_: Any):
        raise llm_client.OpenRouterError(f"OpenRouter request failed (429): {SECRET}")

    monkeypatch.setattr(llm_client, "_post_chat_completion", llm)
    _run_user_turn()
    client.flush()
    exported = _all_exported(span_exporter)
    assert "991823" not in exported and "jane@corp.com" not in exported
    spans = _by_name(span_exporter.get_finished_spans())
    for name in ("llm.interaction", "interaction.turn"):
        attributes = spans[name][0].attributes
        assert attributes["langfuse.observation.level"] == "ERROR"
        # The category is still there to debug with.
        assert attributes["langfuse.observation.status_message"] == "OpenRouter request failed (429)"
    # A failed run keeps its metrics.
    assert _meta(spans["interaction.turn"][0], "llm_calls") == 1
    assert _meta(spans["interaction.turn"][0], "user_messages_sent") == 0


def test_error_text_is_available_with_the_opt_in(exporter, monkeypatch):
    monkeypatch.setattr(get_settings(), "trace_content", True)
    monkeypatch.setenv("LANGFUSE_TRACING_ENVIRONMENT", "development")
    assert SECRET in observability.error_fields(ValueError(SECRET))["status_message"]
    monkeypatch.setenv("LANGFUSE_TRACING_ENVIRONMENT", "production")
    assert observability.error_fields(ValueError(SECRET))["status_message"] == "ValueError"


def _run_gmail_tool(monkeypatch, name, arguments, tool):
    from server.agents.execution_agent import runtime as exec_runtime

    monkeypatch.setattr(exec_runtime, "get_tool_registry", lambda agent_name: {name: tool})
    runtime = exec_runtime.ExecutionAgentRuntime("Mailer")
    return asyncio.run(runtime._execute_tool(name, arguments, "call_1"))


@pytest.mark.parametrize("crashes", [True, False])
def test_failed_tool_status_without_text(exporter, monkeypatch, crashes):
    span_exporter, client = exporter

    def tool(**_: Any):
        if crashes:
            raise RuntimeError(SECRET)
        return {"error": SECRET}

    _run_gmail_tool(monkeypatch, "gmail_execute_draft", {"draft_id": "r-1"}, tool)
    client.flush()
    span = span_exporter.get_finished_spans()[0]
    assert _meta(span, "status") == ("failed" if crashes else "returned_error")
    assert _meta(span, "success") is False
    assert _meta(span, "draft_action") is None  # nothing was sent
    assert "991823" not in _all_exported(span_exporter)


@pytest.mark.parametrize(
    "name, arguments, result, action",
    [
        ("gmail_create_draft", {"recipient_email": "Jane@Corp.com"},
         {"data": {"id": "r-77", "message": {"id": "m1", "threadId": THREAD_ID}}}, "created"),
        ("gmail_execute_draft", {"draft_id": "r-77"}, {"data": {"id": "m1", "threadId": THREAD_ID}}, "sent"),
        ("gmail_delete_draft", {"draft_id": "r-77"}, {"successful": True}, "deleted"),
    ],
)
def test_draft_lifecycle_joins_on_draft_id(exporter, monkeypatch, name, arguments, result, action):
    span_exporter, client = exporter
    _run_gmail_tool(monkeypatch, name, arguments, lambda **_: result)
    client.flush()
    span = span_exporter.get_finished_spans()[0]
    assert _meta(span, "draft_ids") == ["r-77"]
    assert _meta(span, "draft_action") == action
    assert "corp.com" not in str(dict(span.attributes)).lower()


def test_hash_key_is_per_install_and_persistent(tmp_path, monkeypatch):
    def install(directory):
        monkeypatch.setattr(trace_ids, "_KEY_FILE", directory / "key")
        monkeypatch.setattr(trace_ids, "_key", None)
        return trace_ids.hash_thread_id(THREAD_ID)

    first = install(tmp_path / "a")
    assert install(tmp_path / "a") == first  # survives a restart
    assert install(tmp_path / "b") != first  # differs between installs
    assert (tmp_path / "a" / "key").stat().st_mode & 0o077 == 0


def test_prompt_versions_ignore_date_and_agent_name(exporter, monkeypatch):
    span_exporter, client = exporter
    from server.agents.execution_agent import runtime as exec_runtime
    from server.agents.execution_agent.batch_manager import ExecutionBatchManager
    from server.agents.execution_agent.tasks.search_email import system_prompt, tool as search_tool

    sent: List[str] = []

    async def llm(*, system, **_: Any):
        sent.append(system)
        return _final("done")

    monkeypatch.setattr(llm_client, "_post_chat_completion", llm)
    monkeypatch.setattr(exec_runtime, "get_tool_registry", lambda agent_name: {})
    manager = ExecutionBatchManager()
    monkeypatch.setattr(manager, "_dispatch_to_interaction_agent", lambda *a, **k: asyncio.sleep(0))

    for day in ("2026/12/11", "2026/12/12"):
        monkeypatch.setattr(search_tool, "prompt_date", lambda day=day: day)
        asyncio.run(search_tool._run_email_search(
            search_query="x", composio_user_id="u", model="m", api_key="k"))
    for name in ("Reminder setter", "Invoice search"):
        asyncio.run(manager.execute_agent(name, "go"))
    client.flush()
    spans = _by_name(span_exporter.get_finished_spans())

    searches = spans["llm.search"]
    assert [_meta(s, "prompt_date") for s in searches] == ["2026/12/11", "2026/12/12"]
    assert {s.attributes["langfuse.version"] for s in searches} == {system_prompt.PROMPT_VERSION}
    assert "2026/12/11" in sent[0] and "2026/12/12" in sent[1]  # the model still gets the date
    assert len({s.attributes["langfuse.version"] for s in spans["llm.execution"]}) == 1
    assert "Reminder setter" in sent[2] and "Invoice search" in sent[3]
    # Editing the wording does change the version.
    assert observability.prompt_version(system_prompt.PROMPT_TEMPLATE + "!") != system_prompt.PROMPT_VERSION


@pytest.mark.parametrize("kind", ["plain", "draft"])
def test_every_reply_the_user_sees_is_counted(exporter, monkeypatch, kind):
    span_exporter, client = exporter

    async def llm(*, messages, **_: Any):
        if kind == "plain":
            return _final("hello")
        if messages[-1]["role"] == "tool":
            return _final("")
        return _tool_call("send_draft", {"to": "jane@corp.com", "subject": "s", "body": "private body"})

    monkeypatch.setattr(llm_client, "_post_chat_completion", llm)
    _run_user_turn()
    client.flush()
    turn = _by_name(span_exporter.get_finished_spans())["interaction.turn"][0]
    assert _meta(turn, "user_messages_sent") == 1
    assert _meta(turn, "drafts_shown") == (1 if kind == "draft" else 0)
    assert turn.attributes.get("langfuse.observation.output")
    exported = _all_exported(span_exporter)
    assert "private body" not in exported and "jane@corp.com" not in exported


def test_rejected_dispatch_is_visible_and_reuse_has_position(exporter, monkeypatch):
    span_exporter, client = exporter
    from server.agents.interaction_agent.runtime import InteractionAgentRuntime, _LoopSummary, _ToolCall
    from server.agents.interaction_agent import tools

    async def no_run(*_: Any, **__: Any):
        return None

    monkeypatch.setattr(tools._EXECUTION_BATCH_MANAGER, "execute_agent", no_run)
    get_agent_roster().add_agent("First")
    get_agent_roster().add_agent("Second")

    async def scenario():
        runtime = InteractionAgentRuntime()
        summary = _LoopSummary()
        runtime._execute_tool(_ToolCall("bad", "send_message_to_agent", {"agent_name": "X"}), summary)
        runtime._execute_tool(
            _ToolCall("ok", "send_message_to_agent", {"agent_name": "Second", "instructions": "go"}), summary)
        await asyncio.sleep(0)

    asyncio.run(scenario())
    client.flush()
    rejected, reused = _by_name(span_exporter.get_finished_spans())["route.send_message_to_agent"]
    assert _meta(rejected, "tool_call_id") == "bad" and _meta(rejected, "decision") is None
    assert rejected.attributes["langfuse.observation.status_message"] == "Missing required arguments"
    assert _meta(reused, "decision") == "reuse" and _meta(reused, "roster_position") == 2
    assert _meta(reused, "roster_size") == 2


def test_search_result_selection_is_traced(exporter, monkeypatch):
    span_exporter, client = exporter
    from server.agents.execution_agent.tasks.search_email import tool as search_tool

    call = {"id": "c9", "function": {"name": "return_search_results", "arguments": '{"message_ids": ["m1", "m2"]}'}}
    asyncio.run(search_tool._execute_tool_calls(tool_calls=[call], queries=[], emails={}, composio_user_id="u"))
    client.flush()
    span = _by_name(span_exporter.get_finished_spans())["return_search_results"][0]
    assert _meta(span, "tool_call_id") == "c9" and _meta(span, "selected_count") == 2


def test_bad_langfuse_config_never_breaks_the_app(monkeypatch):
    monkeypatch.setenv("LANGFUSE_SAMPLE_RATE", "2")
    observability.set_langfuse_client(None)
    try:
        client = observability.get_langfuse()
        with observability.traced_observation("x") as span:
            span.update(metadata={"a": 1})
        client.update_current_span(metadata={})
        observability.flush_tracing()
    finally:
        observability.set_langfuse_client(None)


def test_dispatch_counter_counts_repeats_and_stays_bounded(monkeypatch):
    monkeypatch.setattr(observability, "_MAX_TRACKED_RESULTS", 3)
    assert observability.record_dispatch(["r"]) == {"r": 1}
    assert observability.record_dispatch(["r"]) == {"r": 2}
    observability.record_dispatch(["a", "b", "c"])
    assert len(observability._dispatch_counts) == 3


def test_tests_use_a_throwaway_data_directory():
    from pathlib import Path
    from server.config import DATA_DIR

    assert DATA_DIR != Path(observability.__file__).resolve().parent / "data"


def _message_agents(*names: Any) -> Dict[str, Any]:
    """One model reply that messages several agents at once; ``None`` leaves the name out."""

    response = _tool_call("send_message_to_agent", {})
    response["choices"][0]["message"]["tool_calls"] = [
        {"id": f"c{i}", "function": {
            "name": "send_message_to_agent", "arguments": json.dumps(
                {"instructions": "go", **({"agent_name": name} if name else {})})}}
        for i, name in enumerate(names)
    ]
    return response


def test_several_dispatches_in_one_turn(exporter, monkeypatch):
    """The roster grows during the turn; what the model was shown does not."""

    span_exporter, client = exporter
    from server.agents.execution_agent import runtime as exec_runtime

    async def llm(*, messages, tools, **_: Any):
        if not tools or messages[-1]["role"] == "tool" or "<new_agent_message>" in messages[0]["content"]:
            return _final("ok")
        if "<new_user_message>" in messages[0]["content"]:
            return _message_agents(None, "Email: Sam", "email sam", "Email: Sam")  # the first is rejected
        return _final("done")

    monkeypatch.setattr(llm_client, "_post_chat_completion", llm)
    monkeypatch.setattr(exec_runtime, "get_tool_registry", lambda agent_name: {})
    _run_user_turn()
    client.flush()
    spans = _by_name(span_exporter.get_finished_spans())

    routes = spans["route.send_message_to_agent"]
    assert [_meta(r, "dispatch_index_in_turn") for r in routes] == [1, 2, 3, 4]
    routes = routes[1:]
    assert [_meta(r, "decision") for r in routes] == ["create", "reuse", "reuse"]
    assert [_meta(r, "roster_size") for r in routes] == [0, 1, 1]
    assert [_meta(r, "requested_name") for r in routes] == ["Email: Sam", "email sam", "Email: Sam"]
    assert {_meta(r, "resolved_agent") for r in routes} == {"Email: Sam"}
    assert [_meta(r, "roster_position") for r in routes] == [None, 1, 1]
    assert {_meta(r, "roster_rendered") for r in routes} == {0}
    # Two spellings, one agent: every run carries the stored name and adds to one history.
    runs = {s.parent.span_id: s for s in spans["execution.run"]}
    runs = [runs[r.context.span_id] for r in routes]
    assert [_meta(r, "agent_name") for r in runs] == ["Email: Sam"] * 3
    assert {_meta(r, "agent_slug") for r in runs} == {"email-sam"}
    assert [_meta(r, "prior_requests") for r in runs] == [0, 1, 2]
    assert [_meta(r, "is_new_agent") for r in runs] == [True, False, False]


def test_turn_output_is_everything_the_user_was_told(exporter, monkeypatch):
    span_exporter, client = exporter
    replies = iter([
        _tool_call("send_message_to_user", {"message": "On it."}),
        _tool_call("send_message_to_user", {"message": "All done."}),
        _final(""),
    ])

    async def llm(**_: Any):
        return next(replies)

    monkeypatch.setattr(llm_client, "_post_chat_completion", llm)
    _run_user_turn()
    client.flush()
    turn = _by_name(span_exporter.get_finished_spans())["interaction.turn"][0]
    assert turn.attributes["langfuse.observation.output"] == "On it.\n\nAll done."


def test_generation_records_returned_model_and_cost(exporter, monkeypatch):
    span_exporter, client = exporter

    async def llm(**_: Any):
        return {**_final("x"), "model": "served-model",
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.0123}}

    monkeypatch.setattr(llm_client, "_post_chat_completion", llm)
    asyncio.run(llm_client.request_chat_completion(model="asked-model", messages=[]))
    client.flush()
    generation = span_exporter.get_finished_spans()[0]
    assert generation.attributes["langfuse.observation.model.name"] == "served-model"
    assert _meta(generation, "requested_model") == "asked-model"
    assert json.loads(generation.attributes["langfuse.observation.cost_details"]) == {"total": 0.0123}


@pytest.fixture()
def composio(monkeypatch):
    """Replace the Composio client; set ``composio.result`` to what Gmail answers."""

    from types import SimpleNamespace
    from server.services.gmail import client as gmail_client

    state = SimpleNamespace(result={"data": {}, "error": None, "successful": True})
    tools = SimpleNamespace(execute=lambda *_, **__: state.result)
    fake = SimpleNamespace(client=SimpleNamespace(tools=tools))
    monkeypatch.setattr(gmail_client, "_get_composio_client", lambda: fake)
    return state


def _gmail_span(exporter, tool: str, arguments: Dict[str, Any]):
    from server.services.gmail import execute_gmail_tool

    span_exporter, client = exporter
    with client.start_as_current_observation(name="parent"):
        execute_gmail_tool(tool, "u", arguments=arguments)
    client.flush()
    assert "sam@seed.example" not in _all_exported(span_exporter)
    assert THREAD_ID not in _all_exported(span_exporter)
    return _by_name(span_exporter.get_finished_spans())[f"tool.{tool}"][0]


def test_blocked_reply_is_recorded_with_its_thread(exporter, composio, monkeypatch):
    monkeypatch.setattr(get_settings(), "block_sends", True)
    span = _gmail_span(
        exporter, "GMAIL_REPLY_TO_THREAD", {"thread_id": THREAD_ID, "recipient_email": "Sam@seed.example"})
    assert _meta(span, "kind") == "send" and _meta(span, "blocked") is True
    assert _meta(span, "thread_id") == trace_ids.hash_thread_id(THREAD_ID)
    assert _meta(span, "recipient") == trace_ids.hash_address("sam@seed.example")


def test_draft_call_joins_draft_to_thread(exporter, composio):
    composio.result = {"data": {"id": "r-77", "message": {"id": "m1", "threadId": THREAD_ID}}, "successful": True}
    span = _gmail_span(exporter, "GMAIL_CREATE_EMAIL_DRAFT", {"recipient_email": "sam@seed.example"})
    assert _meta(span, "kind") == "draft" and _meta(span, "blocked") is False
    assert _meta(span, "draft_id") == "r-77"
    assert _meta(span, "thread_id") == trace_ids.hash_thread_id(THREAD_ID)


def test_forward_is_recorded_with_its_message(exporter, composio):
    """A forward names a message, not a thread."""

    span = _gmail_span(exporter, "GMAIL_FORWARD_MESSAGE", {"message_id": "m1", "recipient_email": "sam@seed.example"})
    assert _meta(span, "kind") == "send"
    assert _meta(span, "message_id") == trace_ids.hash_message_id("m1")


def test_gmail_error_is_visible_without_its_text(exporter, composio):
    composio.result = {"data": {}, "error": SECRET, "successful": False}
    span = _gmail_span(exporter, "GMAIL_FETCH_EMAILS", {"query": "x"})
    assert _meta(span, "kind") == "read"
    assert span.attributes["langfuse.observation.level"] == "WARNING"
    assert "991823" not in _all_exported(exporter[0])


def test_gmail_call_outside_a_trace_makes_no_trace(exporter, composio):
    """The inbox watcher polls every minute; each poll would be its own trace."""

    from server.services.gmail import execute_gmail_tool

    span_exporter, client = exporter
    execute_gmail_tool("GMAIL_FETCH_EMAILS", "u")
    client.flush()
    assert span_exporter.get_finished_spans() == ()


@pytest.mark.parametrize("inside_experiment", [False, True])
def test_step_and_variant_reach_every_span(exporter, monkeypatch, inside_experiment):
    span_exporter, client = exporter
    from server.agents.execution_agent import runtime as exec_runtime
    from server.agents.interaction_agent.runtime import InteractionAgentRuntime

    monkeypatch.setattr(get_settings(), "variant", "fix-1")
    monkeypatch.setattr(llm_client, "_post_chat_completion", _fake_llm)
    monkeypatch.setattr(
        exec_runtime, "get_tool_registry", lambda agent_name: {"gmail_reply_to_thread": lambda **kw: {"sent": True}})

    async def scenario():
        if inside_experiment:
            with client.start_as_current_observation(name="experiment-item-task"):
                await InteractionAgentRuntime().execute("hi", step_id="S7")
        else:
            await InteractionAgentRuntime().execute("hi", step_id="S7")
        await _drain()

    asyncio.run(scenario())
    client.flush()
    spans = [s for s in span_exporter.get_finished_spans() if s.name != "experiment-item-task"]
    assert {"interaction.turn", "route.send_message_to_agent", "execution.run", "llm.execution"} <= {
        s.name for s in spans}
    for span in spans:
        assert "variant:fix-1" in span.attributes["langfuse.trace.tags"], span.name
        assert json.loads(span.attributes["langfuse.trace.metadata.variant"]) == "fix-1"
        assert json.loads(span.attributes["langfuse.trace.metadata.step_id"]) == "S7"


def test_background_traces_carry_the_variant(exporter):
    span_exporter, client = exporter
    with observability.new_trace("trigger-run", "trigger", metadata={"trigger_id": "1"}):
        with observability.traced_observation("work"):
            pass
    client.flush()
    attributes = span_exporter.get_finished_spans()[0].attributes
    assert set(attributes["langfuse.trace.tags"]) == {"trigger", "variant:baseline"}
    assert json.loads(attributes["langfuse.trace.metadata.trigger_id"]) == "1"


def _run_turn_with_execution(monkeypatch, execution_llm, timeout: float = 5) -> None:
    """A user turn whose interaction agent dispatches once; ``execution_llm`` plays the agent it starts."""

    from server.agents.interaction_agent import tools as interaction_tools
    from server.agents.interaction_agent.runtime import InteractionAgentRuntime

    async def llm(*, messages, tools, **_: Any):
        if "send_message_to_agent" in {t["function"]["name"] for t in tools or []}:
            return await _fake_llm(messages=messages, tools=tools)
        return await execution_llm()

    monkeypatch.setattr(llm_client, "_post_chat_completion", llm)
    monkeypatch.setattr(interaction_tools._EXECUTION_BATCH_MANAGER, "timeout_seconds", timeout)

    async def scenario():
        await InteractionAgentRuntime().execute("reply to the invoice")
        await _drain()

    asyncio.run(scenario())


async def _finishes():
    return _final("done")


async def _crashes():
    raise RuntimeError("boom")


async def _hangs():
    await asyncio.sleep(5)


@pytest.mark.parametrize(
    "execution_llm, timeout, outcome",
    [(_finishes, 5, "completed"), (_crashes, 5, "failed"), (_hangs, 0.1, "timed_out")],
)
def test_turn_outcome_is_scored_on_the_trace(exporter, monkeypatch, execution_llm, timeout, outcome):
    """The root closes before the agent it started, so only a score can show how the turn ended."""

    span_exporter, client = exporter
    _run_turn_with_execution(monkeypatch, execution_llm, timeout)
    client.flush()
    root = next(s for s in span_exporter.get_finished_spans() if s.parent is None)
    turn_id = format(root.context.trace_id, "032x")
    assert [(s["name"], s["value"], s["trace_id"], s["score_id"]) for s in client.scores] == [
        ("turn_outcome", outcome, turn_id, f"{turn_id}:turn_outcome")]


async def _take_turns(*messages: str) -> None:
    """Send each message as its own user turn, the next one while the last one's agent still runs."""

    from server.agents.interaction_agent.runtime import InteractionAgentRuntime

    for message in messages:
        await InteractionAgentRuntime().execute(message)
    await _drain()


def _dispatch(agent: str) -> Dict[str, Any]:
    return _tool_call("send_message_to_agent", {"agent_name": agent, "instructions": agent})


def _is_interaction(tools) -> bool:
    return "send_message_to_agent" in {t["function"]["name"] for t in tools or []}


def test_successful_retry_keeps_the_failure(exporter, monkeypatch):
    _, client = exporter
    execution_calls = []

    async def llm(*, messages, tools, **_: Any):
        if not _is_interaction(tools):
            execution_calls.append(1)
            return await (_crashes() if len(execution_calls) == 1 else _finishes())
        retry = "[FAILED]" in messages[0]["content"].split("<new_agent_message>")[-1]
        if messages[-1]["role"] != "tool" and ("<new_user_message>" in messages[0]["content"] or retry):
            return _dispatch("Invoice Email")
        return _final("ok")

    monkeypatch.setattr(llm_client, "_post_chat_completion", llm)
    asyncio.run(_take_turns("reply to the invoice"))
    assert len(execution_calls) == 2
    assert [s["value"] for s in client.scores] == ["failed"]


def test_agent_delivered_before_the_next_one_starts_is_scored_once(exporter, monkeypatch):
    """The first agent fails and is answered while the pass that started it is still running."""

    _, client = exporter

    async def scenario():
        answered = asyncio.Event()

        async def llm(*, messages, tools, **_: Any):
            if not _is_interaction(tools):
                return await (_crashes() if messages[0]["content"] == "first" else _finishes())
            if "<new_agent_message>" in messages[0]["content"]:
                answered.set()
                return _final("ok")
            steps = sum(m["role"] == "tool" for m in messages)
            if steps == 0:
                return _dispatch("first")
            await answered.wait()
            await asyncio.sleep(0.05)  # let the first delivery end
            return _dispatch("second") if steps == 1 else _final("ok")

        monkeypatch.setattr(llm_client, "_post_chat_completion", llm)
        await _take_turns("do two things")

    asyncio.run(scenario())
    assert [s["value"] for s in client.scores] == ["failed"]


def test_assistant_crash_is_not_hidden_by_a_later_success(exporter, monkeypatch):
    """The assistant starts an agent and then crashes; the agent still succeeds."""

    _, client = exporter

    async def llm(*, messages, tools, **_: Any):
        if not _is_interaction(tools):
            return await _finishes()
        if "<new_agent_message>" in messages[0]["content"]:
            return _final("ok")
        return await _crashes() if messages[-1]["role"] == "tool" else _dispatch("Invoice Email")

    monkeypatch.setattr(llm_client, "_post_chat_completion", llm)
    asyncio.run(_take_turns("reply to the invoice"))
    assert [s["value"] for s in client.scores] == ["failed"]


def test_shared_batch_scores_each_turn_with_its_own_outcome(exporter, monkeypatch):
    """Agents of two user turns come back in one batch; the first turn's agent failed."""

    span_exporter, client = exporter

    async def scenario():
        second_started = asyncio.Event()

        async def llm(*, messages, tools, **_: Any):
            if not _is_interaction(tools):
                if messages[0]["content"] == "turn one":
                    await second_started.wait()
                    return await _crashes()
                second_started.set()
                await asyncio.sleep(0.05)  # finish last
                return await _finishes()
            if messages[-1]["role"] == "tool" or "<new_agent_message>" in messages[0]["content"]:
                return _final("ok")
            return _dispatch(messages[0]["content"].split("<new_user_message>\n")[1].split("\n")[0])

        monkeypatch.setattr(llm_client, "_post_chat_completion", llm)
        await _take_turns("turn one", "turn two")

    asyncio.run(scenario())
    client.flush()
    spans = span_exporter.get_finished_spans()
    assert len(_by_name(spans)["deliver-results"]) == 1  # they did share a batch
    turn_of = {
        format(s.context.trace_id, "032x"): s.attributes["langfuse.observation.input"]
        for s in spans if s.parent is None}
    assert {(turn_of[s["trace_id"]], s["value"]) for s in client.scores} == {
        ("turn one", "failed"), ("turn two", "completed")}
    assert len(client.scores) == 2


def test_later_run_in_the_same_trace_keeps_the_failure(exporter, monkeypatch):
    """Both writes use one score ID, so the second replaces the first and must not be better."""

    _, client = exporter
    replies = [_crashes, _finishes]

    async def llm(**_: Any):
        return await replies.pop(0)()

    async def scenario():
        with client.start_as_current_observation(name="experiment-item-task"):
            await _take_turns("one", "two")

    monkeypatch.setattr(llm_client, "_post_chat_completion", llm)
    asyncio.run(scenario())
    assert client.scores[-1]["value"] == "failed"
    assert len({s["score_id"] for s in client.scores}) == 1


def test_crash_outside_the_llm_loop_is_scored(exporter, monkeypatch):
    _, client = exporter
    from server.agents.interaction_agent import runtime as interaction_runtime

    def broken_roster(*_):
        raise RuntimeError("boom")

    monkeypatch.setattr(interaction_runtime, "render_active_agents", broken_roster)
    with pytest.raises(RuntimeError):
        asyncio.run(_take_turns("hi"))
    assert [s["value"] for s in client.scores] == ["failed"]


@pytest.mark.parametrize("reply, outcome", [(_finishes, "completed"), (_crashes, "failed")])
def test_turn_without_an_agent_is_scored(exporter, monkeypatch, reply, outcome):
    _, client = exporter

    async def llm(**_: Any):
        return await reply()

    monkeypatch.setattr(llm_client, "_post_chat_completion", llm)
    _run_user_turn()
    assert [s["value"] for s in client.scores] == [outcome]


@pytest.mark.parametrize("error", [SECRET, None])
def test_failed_gmail_search_is_not_traced_as_success(exporter, composio, monkeypatch, error):
    """Gmail reports a failure in the response, sometimes without an error text."""

    span_exporter, client = exporter
    from server.agents.execution_agent.tasks.search_email import tool as search_tool

    composio.result = {"data": {}, "error": error, "successful": False}
    monkeypatch.setattr(search_tool._LOG_STORE, "record_action", lambda *a, **k: None)

    async def search():
        with client.start_as_current_observation(name="parent"):
            return await search_tool._perform_search(
                arguments={"query": "x"}, queries=[], emails={}, composio_user_id="u")

    result = asyncio.run(search())
    client.flush()
    spans = _by_name(span_exporter.get_finished_spans())
    for name in ("fetch-emails", "tool.GMAIL_FETCH_EMAILS"):
        assert spans[name][0].attributes.get("langfuse.observation.level") == "WARNING", name
    assert _meta(spans["fetch-emails"][0], "status") == "returned_error"
    assert _meta(spans["fetch-emails"][0], "success") is False
    assert "991823" not in _all_exported(span_exporter)
    assert (result.status, result.result_count) == ("success", 0)  # what the agent sees is unchanged


def test_unsuccessful_send_is_not_traced_as_sent(exporter, monkeypatch):
    span_exporter, client = exporter
    _run_gmail_tool(
        monkeypatch, "gmail_execute_draft", {"draft_id": "r-1"},
        lambda **_: {"data": {}, "error": None, "successful": False})
    client.flush()
    span = _by_name(span_exporter.get_finished_spans())["gmail_execute_draft"][0]
    assert _meta(span, "status") == "returned_error"
    assert _meta(span, "draft_action") is None


@pytest.mark.parametrize(
    "response",
    [
        {"error": {"message": SECRET, "code": 502}},
        {"choices": [{"error": {"message": SECRET}, "finish_reason": "error", "message": {"content": ""}}]},
        {"choices": []},
    ],
)
def test_error_inside_an_ok_llm_response_is_an_error(exporter, monkeypatch, response):
    span_exporter, client = exporter

    async def llm(**_: Any):
        return response

    monkeypatch.setattr(llm_client, "_post_chat_completion", llm)
    returned = asyncio.run(llm_client.request_chat_completion(model="m", messages=[]))
    client.flush()
    generation = span_exporter.get_finished_spans()[0]
    assert generation.attributes.get("langfuse.observation.level") == "ERROR"
    assert "991823" not in _all_exported(span_exporter)
    assert returned is response  # callers still get it and react as before


def test_malformed_tool_arguments_are_a_warning(exporter, monkeypatch):
    """The tool still runs with empty arguments, as before; the trace now says so."""

    span_exporter, client = exporter
    from server.agents.execution_agent import runtime as exec_runtime

    broken = _tool_call("gmail_list_drafts", {})
    broken["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = '{"max_results": '
    responses = [broken, _final("done")]
    received = []

    async def llm(**_: Any):
        return responses.pop(0)

    monkeypatch.setattr(llm_client, "_post_chat_completion", llm)
    monkeypatch.setattr(
        exec_runtime, "get_tool_registry", lambda agent_name: {"gmail_list_drafts": lambda **kw: received.append(kw)})
    asyncio.run(exec_runtime.ExecutionAgentRuntime("A").execute("list drafts"))
    client.flush()
    span = _by_name(span_exporter.get_finished_spans())["gmail_list_drafts"][0]
    assert received == [{}]
    assert span.attributes.get("langfuse.observation.level") == "WARNING"
    assert _meta(span, "arguments_malformed") is True


def test_run_labels_reach_every_span(exporter, monkeypatch):
    span_exporter, client = exporter
    from server.agents.interaction_agent.agent import PROMPT_VERSION

    monkeypatch.setattr(get_settings(), "repeat", "2", raising=False)
    monkeypatch.setattr(get_settings(), "seed", "seed-v2", raising=False)
    monkeypatch.setattr(get_settings(), "interaction_agent_model", "model-x")
    _run_turn_with_execution(monkeypatch, _finishes)
    client.flush()
    for span in span_exporter.get_finished_spans():
        assert {"repeat:2", "seed:seed-v2"} <= set(span.attributes["langfuse.trace.tags"]), span.name
        assert json.loads(span.attributes["langfuse.trace.metadata.interaction_model"]) == "model-x"
        assert json.loads(span.attributes["langfuse.trace.metadata.prompt_hash"]) == PROMPT_VERSION


def test_helper_labels_are_on_its_llm_calls_only(exporter, monkeypatch):
    """Cost is per LLM call, so a helper's own calls and its searches must say which helper they are for."""

    span_exporter, client = exporter
    from server.agents.execution_agent.tasks.search_email import tool as search_tool
    from server.agents.interaction_agent.runtime import InteractionAgentRuntime

    async def llm(*, messages, tools, **_: Any):
        if "task_email_search" not in {t["function"]["name"] for t in tools or []}:
            return await _fake_llm(messages=messages, tools=tools) if _is_interaction(tools) else _final("none")
        if messages[-1]["role"] == "tool":
            return _final("done")
        return _tool_call("task_email_search", {"search_query": "invoice"})

    monkeypatch.setattr(llm_client, "_post_chat_completion", llm)
    monkeypatch.setattr(search_tool, "get_active_gmail_user_id", lambda: "u")

    async def scenario():
        await InteractionAgentRuntime().execute("reply to the invoice")
        await _drain()

    asyncio.run(scenario())
    client.flush()
    spans = _by_name(span_exporter.get_finished_spans())
    labels = ("agent_name", "prior_requests", "history_chars", "is_new_agent")
    run = {label: _meta(spans["execution.run"][0], label) for label in labels}
    assert run["agent_name"] == "Invoice Email" and None not in run.values()
    assert len(spans["llm.execution"]) == 2 and len(spans["llm.search"]) == 1
    for span in spans["llm.execution"] + spans["llm.search"]:
        assert {label: _meta(span, label) for label in labels} == run, span.name
    assert len(spans["interaction.turn"]) == 2  # the second one runs right after the helper
    for span in spans["llm.interaction"]:
        assert [_meta(span, label) for label in labels] == [None] * 4
