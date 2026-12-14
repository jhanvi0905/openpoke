"""Simplified Execution Agent Runtime."""

import inspect
import json
import uuid
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field

from .agent import PROMPT_VERSION, ExecutionAgent
from .tools import get_tool_schemas, get_tool_registry
from ...config import get_settings
from ...openrouter_client import request_chat_completion
from ...logging_config import logger
from ...observability import (
    content_if_enabled,
    error_fields,
    estimate_tokens,
    get_langfuse,
    helper_labels,
    payload_sizes,
    returned_error,
    traced_observation,
)
from ...trace_ids import draft_ids_in, participants_in, thread_ids_in, trigger_ids_in

# Tools that only read data are typed `retriever`; everything else is a `tool`.
_READ_ONLY_TOOLS = {
    "task_email_search",
    "gmail_get_contacts",
    "gmail_get_people",
    "gmail_list_drafts",
    "gmail_search_people",
    "listTriggers",
}
_TRIGGER_TOOLS = {"createTrigger", "updateTrigger", "listTriggers"}
# What each tool does to a draft. The app has no confirm/cancel buttons: the user
# answers in chat and the agent then sends or deletes the draft.
_DRAFT_ACTIONS = {
    "gmail_create_draft": "created",
    "gmail_execute_draft": "sent",
    "gmail_delete_draft": "deleted",
}


@dataclass
class ExecutionResult:
    """Result from an execution agent."""
    agent_name: str
    success: bool
    response: str
    error: Optional[str] = None
    tools_executed: List[str] = None
    result_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    turn_id: Optional[str] = None  # the user turn that started this run; only traced


class ExecutionAgentRuntime:
    """Manages the execution of a single agent request."""

    MAX_TOOL_ITERATIONS = 8

    # Initialize execution agent runtime with settings, tools, and agent instance
    def __init__(self, agent_name: str):
        settings = get_settings()
        self.agent = ExecutionAgent(agent_name)
        self.api_key = settings.openrouter_api_key
        self.model = settings.execution_agent_model
        self.tool_registry = get_tool_registry(agent_name=agent_name)
        self.tool_schemas = get_tool_schemas()
        # Read by the batch manager (also when the run times out).
        self.tools_completed = 0
        self.llm_calls = 0

        if not self.api_key:
            raise ValueError("OpenRouter API key not configured. Set OPENROUTER_API_KEY environment variable.")

    # Main execution loop for running agent with LLM calls and tool execution
    async def execute(self, instructions: str) -> ExecutionResult:
        """Execute the agent with given instructions."""
        try:
            # Build system prompt with history
            system_prompt = self.agent.build_system_prompt_with_history()
            base_prompt = self.agent.build_system_prompt()
            # Includes the current request, which is logged before the run starts.
            history_chars = len(system_prompt) - len(base_prompt)
            helper_labels.set({**helper_labels.get(), "history_chars": history_chars})
            get_langfuse().update_current_span(
                version=PROMPT_VERSION,
                metadata={
                    "history_chars": history_chars,
                    "system_prompt_tokens_est": estimate_tokens(system_prompt),
                    "prompt_version": PROMPT_VERSION,
                },
            )

            # Start conversation with the instruction
            messages = [{"role": "user", "content": instructions}]
            tools_executed: List[str] = []
            final_response: Optional[str] = None

            for iteration in range(self.MAX_TOOL_ITERATIONS):
                logger.info(
                    f"[{self.agent.name}] Requesting plan (iteration {iteration + 1})"
                )
                response = await self._make_llm_call(system_prompt, messages, with_tools=True)
                assistant_message = response.get("choices", [{}])[0].get("message", {})

                if not assistant_message:
                    raise RuntimeError("LLM response did not include an assistant message")

                raw_tool_calls = assistant_message.get("tool_calls", []) or []
                parsed_tool_calls = self._extract_tool_calls(raw_tool_calls)

                assistant_entry: Dict[str, Any] = {
                    "role": "assistant",
                    "content": assistant_message.get("content", "") or "",
                }
                if raw_tool_calls:
                    assistant_entry["tool_calls"] = raw_tool_calls
                messages.append(assistant_entry)

                if not parsed_tool_calls:
                    final_response = assistant_entry["content"] or "No action required."
                    break

                for tool_call in parsed_tool_calls:
                    tool_name = tool_call.get("name", "")
                    tool_args = tool_call.get("arguments", {})
                    call_id = tool_call.get("id")

                    if not tool_name:
                        logger.warning("Tool call missing name: %s", tool_call)
                        failure = {"error": "Tool call missing name; unable to execute."}
                        tool_message = {
                            "role": "tool",
                            "tool_call_id": call_id or "unknown_tool",
                            "content": self._format_tool_result(
                                tool_name or "<unknown>", False, failure, tool_args
                            ),
                        }
                        messages.append(tool_message)
                        continue

                    tools_executed.append(tool_name)
                    logger.info(f"[{self.agent.name}] Executing tool: {tool_name}")

                    success, result = await self._execute_tool(
                        tool_name, tool_args, call_id, malformed=tool_call["malformed"]
                    )
                    self.tools_completed += 1

                    if success:
                        logger.info(f"[{self.agent.name}] Tool {tool_name} completed successfully")
                        record_payload = self._safe_json_dump(result)
                    else:
                        error_detail = result.get("error") if isinstance(result, dict) else str(result)
                        logger.warning(f"[{self.agent.name}] Tool {tool_name} failed: {error_detail}")
                        record_payload = error_detail

                    self.agent.record_tool_execution(
                        tool_name,
                        self._safe_json_dump(tool_args),
                        record_payload
                    )

                    tool_message = {
                        "role": "tool",
                        "tool_call_id": call_id or tool_name,
                        "content": self._format_tool_result(tool_name, success, result, tool_args),
                    }
                    messages.append(tool_message)

            else:
                raise RuntimeError("Reached tool iteration limit without final response")

            if final_response is None:
                raise RuntimeError("LLM did not return a final response")

            self.agent.record_response(final_response)

            return ExecutionResult(
                agent_name=self.agent.name,
                success=True,
                response=final_response,
                tools_executed=tools_executed
            )

        except Exception as e:
            logger.error(f"[{self.agent.name}] Execution failed: {e}")
            error_msg = str(e)
            failure_text = f"Failed to complete task: {error_msg}"
            self.agent.record_response(f"Error: {error_msg}")

            return ExecutionResult(
                agent_name=self.agent.name,
                success=False,
                response=failure_text,
                error=error_msg
            )

    # Execute OpenRouter API call with system prompt, messages, and optional tool schemas
    async def _make_llm_call(self, system_prompt: str, messages: List[Dict], with_tools: bool) -> Dict:
        """Make an LLM call."""
        tools_to_send = self.tool_schemas if with_tools else None
        logger.info(f"[{self.agent.name}] Calling LLM with model: {self.model}, tools: {len(tools_to_send) if tools_to_send else 0}")
        self.llm_calls += 1
        return await request_chat_completion(
            model=self.model,
            messages=messages,
            system=system_prompt,
            api_key=self.api_key,
            tools=tools_to_send,
            observation_name="llm.execution",
            # Each agent's system prompt embeds its own history, so key per agent.
            prompt_cache_key=f"execution-{self.agent.name}",
            # The system prompt embeds this agent's name and history; version the template.
            prompt_version=PROMPT_VERSION,
        )

    # Parse and validate tool calls from LLM response into structured format
    def _extract_tool_calls(self, raw_tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract tool calls from an assistant message."""
        tool_calls: List[Dict[str, Any]] = []

        for tool in raw_tools:
            function = tool.get("function", {})
            name = function.get("name", "")
            args = function.get("arguments", "")
            malformed = False

            if isinstance(args, str):
                try:
                    args = json.loads(args) if args else {}
                except json.JSONDecodeError:
                    args = {}
                    malformed = True  # only traced; the tool still runs

            if name:
                tool_calls.append({
                    "id": tool.get("id"),
                    "name": name,
                    "arguments": args,
                    "malformed": malformed,
                })

        return tool_calls

    # Safely convert objects to JSON with fallback to string representation
    def _safe_json_dump(self, payload: Any) -> str:
        """Serialize payload to JSON, falling back to string representation."""
        try:
            return json.dumps(payload, default=str)
        except TypeError:
            return str(payload)

    # Format tool execution results into JSON structure for LLM consumption
    def _format_tool_result(
        self,
        tool_name: str,
        success: bool,
        result: Any,
        arguments: Dict[str, Any],
    ) -> str:
        """Build a structured string for tool responses."""
        if success:
            payload: Dict[str, Any] = {
                "tool": tool_name,
                "status": "success",
                "arguments": arguments,
                "result": result,
            }
        else:
            error_detail = result.get("error") if isinstance(result, dict) else str(result)
            payload = {
                "tool": tool_name,
                "status": "error",
                "arguments": arguments,
                "error": error_detail,
            }
        return self._safe_json_dump(payload)

    # Execute tool function from registry with error handling and async support
    async def _execute_tool(
        self, tool_name: str, arguments: Dict, call_id: Optional[str] = None, malformed: bool = False
    ) -> Tuple[bool, Any]:
        """Execute a tool inside its own Langfuse observation. Returns (success, result)."""
        with traced_observation(
            name=tool_name,
            as_type="retriever" if tool_name in _READ_ONLY_TOOLS else "tool",
            input=content_if_enabled(arguments),
        ) as observation:
            success, result = await self._run_tool(tool_name, arguments)

            # Some tools report failures in their result instead of raising.
            error = returned_error(result)
            if not success:
                status = "failed"
                error = error or "Tool failed"
            else:
                status = "returned_error" if error else "success"

            is_trigger_tool = tool_name in _TRIGGER_TOOLS
            metadata: Dict[str, Any] = {
                "status": status,
                "success": status == "success",
                "tool_call_id": call_id,
                "thread_ids_in_args": thread_ids_in(arguments),
                "thread_ids_in_result": thread_ids_in(result),
                "participants": participants_in([arguments, result]),
                "trigger_ids": trigger_ids_in([arguments, result], trigger_tool=is_trigger_tool),
                "draft_ids": draft_ids_in([arguments, result]),
                # Sizes only: shows which tool output inflates later prompts.
                **payload_sizes(arguments, result),
            }
            if isinstance(result, list):
                metadata["result_count"] = len(result)
            if status == "success" and tool_name in _DRAFT_ACTIONS:
                metadata["draft_action"] = _DRAFT_ACTIONS[tool_name]
            if malformed:
                metadata["arguments_malformed"] = True
                error = error or "Failed to parse tool arguments"
            observation.update(
                output=content_if_enabled(result),
                metadata=metadata,
                **error_fields(error, level="ERROR" if not success else "WARNING"),
            )
            return success, result

    async def _run_tool(self, tool_name: str, arguments: Dict) -> Tuple[bool, Any]:
        tool_func = self.tool_registry.get(tool_name)
        if not tool_func:
            return False, {"error": f"Unknown tool: {tool_name}"}

        try:
            result = tool_func(**arguments)
            if inspect.isawaitable(result):
                result = await result
            return True, result
        except Exception as e:
            return False, {"error": str(e)}
