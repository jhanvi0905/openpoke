"""Summarization under a slow or failing LLM: timeout, saved state, router history (#32)."""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List

import pytest

from server.config import get_settings
from server.openrouter_client import OpenRouterError
from server.openrouter_client import client as llm_client
from server.services.conversation.log import get_conversation_log
from server.services.conversation.summarization import working_memory_log as working_memory_module
from server.services.conversation.summarization.summarizer import summarize_conversation
from server.services.conversation.summarization.working_memory_log import WorkingMemoryLog


@pytest.fixture()
def conversation(tmp_path, monkeypatch):
    conversation = get_conversation_log()
    monkeypatch.setattr(conversation, "_path", tmp_path / "conversation.log")
    working_memory = WorkingMemoryLog(tmp_path / "working_memory.log")
    monkeypatch.setattr(conversation, "_working_memory_log", working_memory)
    monkeypatch.setattr(working_memory_module, "_working_memory_log", working_memory)

    settings = get_settings()
    monkeypatch.setattr(settings, "openrouter_api_key", "test-key")
    monkeypatch.setattr(settings, "conversation_summary_threshold", 2)
    monkeypatch.setattr(settings, "conversation_summary_tail_size", 1)
    return conversation, working_memory


def _final(text: str) -> Dict[str, Any]:
    return {"choices": [{"finish_reason": "stop", "message": {"content": text}}]}


def test_summarizer_uses_its_own_timeout(conversation, monkeypatch):
    log, _ = conversation
    monkeypatch.setattr(get_settings(), "summarizer_timeout_seconds", 123.0)
    timeouts: List[float] = []

    async def llm(*, timeout: float, **_: Any):
        timeouts.append(timeout)
        return _final("summary")

    monkeypatch.setattr(llm_client, "_post_chat_completion", llm)
    for n in range(3):
        log.record_user_message(f"message {n}")

    assert asyncio.run(summarize_conversation()) is True
    assert timeouts == [123.0]


@pytest.mark.parametrize("effort", [None, "low"])
def test_summarizer_sends_its_reasoning_effort(conversation, monkeypatch, effort):
    log, _ = conversation
    monkeypatch.setattr(get_settings(), "summarizer_reasoning_effort", effort)
    efforts: List[Any] = []

    async def llm(*, reasoning_effort: Any, **_: Any):
        efforts.append(reasoning_effort)
        return _final("summary")

    monkeypatch.setattr(llm_client, "_post_chat_completion", llm)
    for n in range(3):
        log.record_user_message(f"message {n}")

    assert asyncio.run(summarize_conversation()) is True
    assert efforts == [effort]


def test_failed_summarization_keeps_the_saved_summary(conversation, monkeypatch):
    log, working_memory = conversation

    async def summarize(**_: Any):
        return _final("first summary")

    async def fail(**_: Any):
        raise OpenRouterError("OpenRouter request failed: ReadTimeout")

    monkeypatch.setattr(llm_client, "_post_chat_completion", summarize)
    for n in range(3):
        log.record_user_message(f"message {n}")
    asyncio.run(summarize_conversation())

    monkeypatch.setattr(llm_client, "_post_chat_completion", fail)
    for n in range(3, 6):
        log.record_user_message(f"message {n}")
    with pytest.raises(OpenRouterError):
        asyncio.run(summarize_conversation())

    after = working_memory.load_summary_state()
    assert (after.summary_text, after.last_index) == ("first summary", 1)


def test_router_history_stays_bounded_while_summarization_fails(conversation, monkeypatch):
    from server.agents.interaction_agent.runtime import InteractionAgentRuntime

    log, _ = conversation
    router_inputs: List[str] = []

    async def llm(*, messages, tools, **_: Any):
        if not tools:
            raise OpenRouterError("OpenRouter request failed: ReadTimeout")
        router_inputs.append(messages[0]["content"])
        return _final("")

    monkeypatch.setattr(llm_client, "_post_chat_completion", llm)
    for n in range(6):
        log.record_user_message(f"message {n}")

    asyncio.run(InteractionAgentRuntime().execute("newest"))

    history = router_inputs[0]
    assert "message 2" not in history
    assert all(f"message {n}" in history for n in (3, 4, 5))
