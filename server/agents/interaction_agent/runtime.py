"""Interaction Agent Runtime - handles LLM calls for user and agent turns."""

import asyncio
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from langfuse import propagate_attributes

from .agent import (
    PROMPT_VERSION,
    build_system_prompt,
    prepare_message_with_history,
    render_active_agents,
)
from .tools import (
    ToolResult,
    chosen_agent_seen,
    describe_search,
    format_tool_result,
    get_tool_schemas,
    handle_tool_call,
    parse_tool_arguments,
    search_is_offered,
)
from ...config import get_settings
from ...services.conversation import get_conversation_log, get_working_memory_log
from ...openrouter_client import request_chat_completion
from ...logging_config import logger
from ...observability import (
    assistant_pass,
    capture_content,
    content_if_enabled,
    dispatch_counts,
    error_fields,
    estimate_tokens,
    get_session_id,
    has_active_trace,
    new_trace,
    payload_sizes,
    record_turn_outcome,
    trace_labels,
    traced_observation,
    tracing_only,
)
from ...services.execution import get_agent_roster
from ...trace_ids import participants_in


@dataclass
class InteractionResult:
    """Result from the interaction agent."""

    success: bool
    response: str
    error: Optional[str] = None
    execution_agents_used: int = 0


@dataclass
class _ToolCall:
    """Parsed tool invocation from an LLM response."""

    identifier: Optional[str]
    name: str
    arguments: Dict[str, Any]


@dataclass
class _LoopSummary:
    """Aggregate information produced by the interaction loop."""

    last_assistant_text: str = ""
    user_messages: List[str] = field(default_factory=list)
    tool_names: List[str] = field(default_factory=list)
    execution_agents: Set[str] = field(default_factory=set)
    dispatches: List[Dict[str, Any]] = field(default_factory=list)
    searches: List[Dict[str, Any]] = field(default_factory=list)
    agents_listed: List[str] = field(default_factory=list)
    # By searches whose results the model has read, so not those in the reply being handled.
    agents_found: List[str] = field(default_factory=list)
    llm_calls: int = 0
    drafts_shown: int = 0
    plain_replies: int = 0
    roster_rendered: int = 0
    roster_chars: int = 0


class InteractionAgentRuntime:
    """Manages the interaction agent's request processing."""

    MAX_TOOL_ITERATIONS = 8

    # Initialize interaction agent runtime with settings and service dependencies
    def __init__(self) -> None:
        settings = get_settings()
        self.api_key = settings.openrouter_api_key
        self.model = settings.interaction_agent_model
        self.settings = settings
        self.conversation_log = get_conversation_log()
        self.working_memory_log = get_working_memory_log()
        self.tool_schemas = get_tool_schemas()

        if not self.api_key:
            raise ValueError(
                "OpenRouter API key not configured. Set OPENROUTER_API_KEY environment variable."
            )

    # Main entry point for processing user messages through the LLM interaction loop
    async def execute(self, user_message: str, *, step_id: Optional[str] = None) -> InteractionResult:
        """Handle a user-authored message (starts a new trace).

        When called inside an existing trace (e.g. a Langfuse dataset experiment
        task), the caller owns the trace name and session, so we only add the
        tags; otherwise experiment runs would be filed under the live conversation.
        ``step_id`` labels every span of the turn, so a test script can find its steps.
        """

        labels = {"interaction_model": self.model, "prompt_hash": PROMPT_VERSION}
        if step_id:
            labels["step_id"] = step_id
        if has_active_trace():
            with propagate_attributes(**trace_labels("user-turn", **labels)):
                return await self._run_traced(user_message, message_type="user")
        with new_trace("user-turn", "user-turn", metadata=labels):
            return await self._run_traced(user_message, message_type="user")

    # Handle incoming messages from execution agents and generate appropriate responses
    async def handle_agent_message(
        self,
        agent_message: str,
        result_ids: Optional[List[str]] = None,
        turn_ids: Optional[List[Optional[str]]] = None,
    ) -> InteractionResult:
        """Process a status update emitted by an execution agent.

        Runs inside the ``deliver-results`` span, so it joins the trace of the
        execution that completed the batch. Callers without a trace (e.g. a
        future background notifier) get their own ``agent-message`` trace in the
        current session instead of an unnamed orphan. ``turn_ids`` are the
        user turns that started these executions and are only traced.
        """

        if has_active_trace():
            return await self._run_traced(
                agent_message, message_type="agent", result_ids=result_ids or [], turn_ids=turn_ids
            )
        with new_trace("agent-message", "agent-message"):
            return await self._run_traced(
                agent_message, message_type="agent", result_ids=result_ids or [], turn_ids=turn_ids
            )

    # Shared traced wrapper for user turns and agent-result turns
    async def _run_traced(
        self,
        text: str,
        *,
        message_type: str,
        result_ids: Optional[List[str]] = None,
        turn_ids: Optional[List[Optional[str]]] = None,
    ) -> InteractionResult:
        system_prompt = build_system_prompt()
        is_user = message_type == "user"

        with traced_observation(
            name="interaction.turn",
            as_type="agent",
            # Only the user's own turn carries text. Agent results, and the replies
            # written from them, can quote emails, so they need the opt-in.
            input=text if is_user else content_if_enabled(text),
            version=PROMPT_VERSION,
        ) as span, assistant_pass(turn_ids) as scored_turns:
            # Reloads roster.json, and may rank by the embedding model: off the event loop, which serves every request.
            roster_text, names_shown, search_method = await asyncio.to_thread(render_active_agents, text)
            roster_names = get_agent_roster().get_agents()
            with tracing_only():
                span.update(
                    metadata={
                        "trigger": message_type,
                        "router_roster": self.settings.router_roster,
                        # What ranked the short list's matches, BM25 if the model failed; None for the full list.
                        "search_method": search_method,
                        "roster_size": len(roster_names),
                        "roster_names_shown": names_shown,
                        "roster_tokens_est": estimate_tokens(roster_text),
                        "prompt_version": PROMPT_VERSION,
                        "result_ids": result_ids or [],
                        "result_dispatch_counts": dispatch_counts(result_ids or []),
                        "flags": {
                            "trace_content": capture_content(),
                            "summarization": self.settings.summarization_enabled,
                        },
                    }
                )

            # Filled in as the run progresses, so a failed run keeps its metrics.
            summary = _LoopSummary(
                agents_listed=names_shown, roster_rendered=len(names_shown), roster_chars=len(roster_text)
            )
            result, prompt_tokens_est = await self._process(
                text, system_prompt, message_type, roster_text, summary
            )

            reply = "\n\n".join(summary.user_messages) or result.response
            if not reply and summary.drafts_shown:
                reply = "(email draft shown to the user)"
            with tracing_only():
                span.update(
                    output=(reply if is_user else content_if_enabled(reply)) or None,
                    metadata={
                        "prompt_tokens_est": prompt_tokens_est,
                        "llm_calls": summary.llm_calls,
                        "tools_called": summary.tool_names,
                        "dispatches": summary.dispatches,
                        "search_count": len(summary.searches),
                        "searches": summary.searches,
                        # Everything the user saw: messages, drafts and plain-text replies.
                        "user_messages_sent": (
                            len(summary.user_messages) + summary.drafts_shown + summary.plain_replies
                        ),
                        "drafts_shown": summary.drafts_shown,
                        "flag_possible_duplicate": any(
                            d.get("flag_possible_duplicate") for d in summary.dispatches
                        ),
                    },
                    **error_fields(result.error),
                )
            # The root closes before the agents it started, so how the turn ended goes on
            # the trace as a score, once nothing is left running. No score: never finished.
            if not result.success:
                record_turn_outcome(scored_turns, "failed")
            return result

    # Run one interaction turn: log the message, loop with the LLM, record the reply
    async def _process(
        self,
        text: str,
        system_prompt: str,
        message_type: str,
        active_agents: str,
        summary: _LoopSummary,
    ) -> tuple[InteractionResult, int]:
        prompt_tokens_est = 0
        try:
            transcript_before = self._load_conversation_transcript()
            if message_type == "user":
                self.conversation_log.record_user_message(text)
                logger.info("Processing user message through interaction agent")
            else:
                self.conversation_log.record_agent_message(text)
                logger.info("Processing execution agent results")

            messages = prepare_message_with_history(
                text, transcript_before, message_type=message_type, active_agents=active_agents
            )
            prompt_tokens_est = estimate_tokens(system_prompt) + sum(
                estimate_tokens(str(m.get("content") or "")) for m in messages
            )

            await self._run_interaction_loop(system_prompt, messages, summary)

            final_response = self._finalize_response(summary)

            if final_response and not summary.user_messages:
                self.conversation_log.record_reply(final_response)
                summary.plain_replies += 1

            return (
                InteractionResult(
                    success=True,
                    response=final_response,
                    execution_agents_used=len(summary.execution_agents),
                ),
                prompt_tokens_est,
            )

        except Exception as exc:
            label = "Interaction agent" if message_type == "user" else "Interaction agent (agent message)"
            logger.error(f"{label} failed", extra={"error": str(exc)})
            return (
                InteractionResult(success=False, response="", error=str(exc)),
                prompt_tokens_est,
            )

    # Core interaction loop that handles LLM calls and tool executions until completion
    async def _run_interaction_loop(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        summary: _LoopSummary,
    ) -> None:
        """Iteratively query the LLM until it issues a final response."""

        for iteration in range(self.MAX_TOOL_ITERATIONS):
            summary.llm_calls += 1
            summary.agents_found = [name for search in summary.searches for name in search["agents_found"]]
            response = await self._make_llm_call(system_prompt, messages)
            assistant_message = self._extract_assistant_message(response)

            assistant_content = (assistant_message.get("content") or "").strip()
            if assistant_content:
                summary.last_assistant_text = assistant_content

            raw_tool_calls = assistant_message.get("tool_calls") or []
            parsed_tool_calls = self._parse_tool_calls(raw_tool_calls)

            assistant_entry: Dict[str, Any] = {
                "role": "assistant",
                "content": assistant_message.get("content", "") or "",
            }
            if raw_tool_calls:
                assistant_entry["tool_calls"] = raw_tool_calls
            messages.append(assistant_entry)

            if not parsed_tool_calls:
                break

            for tool_call in parsed_tool_calls:
                summary.tool_names.append(tool_call.name)

                if tool_call.name == "search_agents":  # may rank by the embedding model, so off the event loop
                    result = await asyncio.to_thread(self._execute_tool, tool_call, summary)
                else:
                    result = self._execute_tool(tool_call, summary)

                if tool_call.name == "send_message_to_agent" and result.success:
                    # The stored name, so two spellings count as one agent.
                    summary.execution_agents.add(result.payload["agent_name"])
                if result.user_message:
                    summary.user_messages.append(result.user_message)
                if result.draft_shown:
                    summary.drafts_shown += 1
                if tool_call.name == "send_message_to_agent" and result.trace_info:
                    summary.dispatches.append(result.trace_info)

                tool_message = {
                    "role": "tool",
                    "tool_call_id": tool_call.identifier or tool_call.name,
                    "content": format_tool_result(tool_call.name, tool_call.arguments, result),
                }
                messages.append(tool_message)
        else:
            raise RuntimeError("Reached tool iteration limit without final response")

        if not summary.user_messages and not summary.last_assistant_text:
            logger.warning("Interaction loop exited without assistant content")

    # Load conversation history, preferring summarized version if available
    def _load_conversation_transcript(self) -> str:
        if self.settings.summarization_enabled:
            rendered = self.working_memory_log.render_transcript(
                max_entries=self.settings.conversation_summary_threshold
                + max(self.settings.conversation_summary_tail_size, 0)
            )
            if rendered.strip():
                return rendered
        return self.conversation_log.load_transcript()

    # Execute API call to OpenRouter with system prompt, messages, and tool schemas
    async def _make_llm_call(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Make an LLM call via OpenRouter."""

        logger.debug(
            "Interaction agent calling LLM",
            extra={"model": self.model, "tools": len(self.tool_schemas)},
        )
        return await request_chat_completion(
            model=self.model,
            messages=messages,
            system=system_prompt,
            api_key=self.api_key,
            tools=self.tool_schemas,
            observation_name="llm.interaction",
            # Same key for every run in a conversation, so runs reuse the cached history prefix.
            prompt_cache_key=f"interaction-{get_session_id()}",
        )

    # Extract the assistant's message from the OpenRouter API response structure
    def _extract_assistant_message(self, response: Dict[str, Any]) -> Dict[str, Any]:
        """Return the assistant message from the raw response payload."""

        choice = (response.get("choices") or [{}])[0]
        message = choice.get("message")
        if not isinstance(message, dict):
            raise RuntimeError("LLM response did not include an assistant message")
        return message

    # Convert raw LLM tool calls into structured _ToolCall objects with validation
    def _parse_tool_calls(self, raw_tool_calls: List[Dict[str, Any]]) -> List[_ToolCall]:
        """Normalize tool call payloads from the LLM."""

        parsed: List[_ToolCall] = []
        for raw in raw_tool_calls:
            function_block = raw.get("function") or {}
            name = function_block.get("name")
            if not isinstance(name, str) or not name:
                logger.warning("Skipping tool call without name", extra={"tool": raw})
                continue

            arguments, error = parse_tool_arguments(function_block.get("arguments"))
            if error:
                logger.warning("Tool call arguments invalid", extra={"tool": name, "error": error})
                parsed.append(
                    _ToolCall(
                        identifier=raw.get("id"),
                        name=name,
                        arguments={"__invalid_arguments__": error},
                    )
                )
                continue

            parsed.append(
                _ToolCall(identifier=raw.get("id"), name=name, arguments=arguments)
            )

        return parsed

    # Execute tool calls inside a Langfuse `tool` observation
    def _execute_tool(self, tool_call: _ToolCall, summary: _LoopSummary) -> ToolResult:
        """Run a tool and trace it.

        ``send_message_to_agent`` is the routing decision: the agent it starts
        inherits this context, so its ``execution.run`` nests under this span.
        """

        routing: Dict[str, Any] = {}
        if tool_call.name == "send_message_to_agent":
            routing = {
                "requested_name": tool_call.arguments.get("agent_name"),
                "roster_rendered": summary.roster_rendered,
                "roster_chars": summary.roster_chars,
                "dispatch_index_in_turn": summary.tool_names.count(tool_call.name),  # rejected ones count too
                "rejected_by_cap": False,  # nothing limits the roster yet
            }

        with traced_observation(
            name=f"route.{tool_call.name}" if routing else tool_call.name,
            as_type="tool",
            input=content_if_enabled(tool_call.arguments),
        ) as observation:
            result = self._run_tool(tool_call)
            with tracing_only():
                self._note_routing(tool_call, result, summary, routing)
            error = None
            if not result.success:
                payload = result.payload
                error = (payload.get("error") if isinstance(payload, dict) else None) or "Tool failed"
            with tracing_only():
                observation.update(
                    output=content_if_enabled(result.payload),
                    metadata={
                        "status": "success" if result.success else "failed",
                        "success": result.success,
                        "tool_call_id": tool_call.identifier,
                        "participants": participants_in(tool_call.arguments),
                        **payload_sizes(tool_call.arguments, result.payload),
                        **routing,
                        **(result.trace_info or {}),
                    },
                    **error_fields(error),
                )
            return result

    # Tracing only: add what a search found, or whether the chosen agent had been shown
    def _note_routing(
        self, tool_call: _ToolCall, result: ToolResult, summary: _LoopSummary, routing: Dict[str, Any]
    ) -> None:
        if tool_call.name == "search_agents" and search_is_offered():
            search = describe_search(result)
            routing.update(search)
            if capture_content():  # the router writes the query from the user's message
                search = {"query": tool_call.arguments.get("query"), **search}
            summary.searches.append(search)
        elif tool_call.name == "send_message_to_agent" and result.trace_info:
            created = [d["resolved_agent"] for d in summary.dispatches if d["decision"] == "create"]
            result.trace_info["chosen_agent_seen"] = chosen_agent_seen(
                result.trace_info["resolved_agent"],
                result.trace_info["decision"] == "create",
                listed=summary.agents_listed, found=summary.agents_found, created=created,
            )

    # Execute tool calls with error handling and logging, returning standardized results
    def _run_tool(self, tool_call: _ToolCall) -> ToolResult:
        """Execute a tool call and convert low-level errors into structured results."""

        if "__invalid_arguments__" in tool_call.arguments:
            error = tool_call.arguments["__invalid_arguments__"]
            self._log_tool_invocation(tool_call, stage="rejected", detail={"error": error})
            return ToolResult(success=False, payload={"error": error})

        try:
            self._log_tool_invocation(tool_call, stage="start")
            result = handle_tool_call(tool_call.name, tool_call.arguments, tool_call.identifier)
        except Exception as exc:  # pragma: no cover - defensive
            logger.error(
                "Tool execution crashed",
                extra={"tool": tool_call.name, "error": str(exc)},
            )
            self._log_tool_invocation(
                tool_call,
                stage="error",
                detail={"error": str(exc)},
            )
            return ToolResult(success=False, payload={"error": str(exc)})

        if not isinstance(result, ToolResult):
            logger.warning(
                "Tool did not return ToolResult; coercing",
                extra={"tool": tool_call.name},
            )
            wrapped = ToolResult(success=True, payload=result)
            self._log_tool_invocation(tool_call, stage="done", result=wrapped)
            return wrapped

        status = "success" if result.success else "error"
        logger.debug(
            "Tool executed",
            extra={
                "tool": tool_call.name,
                "status": status,
            },
        )
        self._log_tool_invocation(tool_call, stage="done", result=result)
        return result

    # Log tool execution stages (start, done, error) with structured metadata
    def _log_tool_invocation(
        self,
        tool_call: _ToolCall,
        *,
        stage: str,
        result: Optional[ToolResult] = None,
        detail: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Emit structured logs for tool lifecycle events."""

        cleaned_args = {
            key: value
            for key, value in tool_call.arguments.items()
            if key != "__invalid_arguments__"
        }

        log_payload: Dict[str, Any] = {
            "tool": tool_call.name,
            "stage": stage,
            "arguments": cleaned_args,
        }

        if result is not None:
            log_payload["success"] = result.success
            if result.payload is not None:
                log_payload["payload"] = result.payload

        if detail:
            log_payload.update(detail)

        if stage == "done":
            logger.info(f"Tool '{tool_call.name}' completed")
        elif stage in {"error", "rejected"}:
            logger.warning(f"Tool '{tool_call.name}' {stage}")
        else:
            logger.debug(f"Tool '{tool_call.name}' {stage}")

    # Determine final user-facing response from interaction loop summary
    def _finalize_response(self, summary: _LoopSummary) -> str:
        """Decide what text should be exposed to the user as the final reply."""

        if summary.user_messages:
            return summary.user_messages[-1]

        return summary.last_assistant_text
