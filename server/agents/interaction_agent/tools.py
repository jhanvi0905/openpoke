"""Tool definitions for interaction agent."""

import asyncio
import json
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, Optional, Tuple

from ...config import get_settings
from ...logging_config import logger
from ...observability import estimate_tokens, start_turn_work, tracing_only
from ...services.conversation import get_conversation_log
from ...services.execution import (
    agent_slug,
    find_similar_name,
    get_agent_roster,
    get_execution_agent_logs,
    search_cards,
)
from ...trace_ids import ids_in_text
from ..execution_agent.batch_manager import ExecutionBatchManager


@dataclass
class ToolResult:
    """Standardized payload returned by interaction-agent tools."""

    success: bool
    payload: Any = None
    user_message: Optional[str] = None
    recorded_reply: bool = False
    draft_shown: bool = False
    # Tracing-only details; never sent back to the LLM.
    trace_info: Optional[Dict[str, Any]] = None

# Tool schemas for OpenRouter
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "send_message_to_agent",
            "description": "Deliver instructions to a specific execution agent. Creates a new agent if the name doesn't exist in the roster, or reuses an existing one.",
            "parameters": {
                "type": "object",
                "properties": {
                    "agent_name": {
                        "type": "string",
                        "description": "Human-readable agent name describing its purpose (e.g., 'Vercel Job Offer', 'Email to Sharanjeet'). This name will be used to identify and potentially reuse the agent."
                    },
                    "instructions": {"type": "string", "description": "Instructions for the agent to execute."},
                },
                "required": ["agent_name", "instructions"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_message_to_user",
            "description": "Deliver a natural-language response directly to the user. Use this for updates, confirmations, or any assistant response the user should see immediately.",
            "parameters": {
                "type": "object",
                "properties": {
                    "message": {
                        "type": "string",
                        "description": "Plain-text message that will be shown to the user and recorded in the conversation log.",
                    },
                },
                "required": ["message"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_draft",
            "description": "Record an email draft so the user can review the exact text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {
                        "type": "string",
                        "description": "Recipient email for the draft.",
                    },
                    "subject": {
                        "type": "string",
                        "description": "Email subject for the draft.",
                    },
                    "body": {
                        "type": "string",
                        "description": "Email body content (plain text).",
                    },
                },
                "required": ["to", "subject", "body"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wait",
            "description": "Wait silently when a message is already in conversation history to avoid duplicating responses. Adds a <wait> log entry that is not visible to the user.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Brief explanation of why waiting (e.g., 'Message already sent', 'Draft already created').",
                    },
                },
                "required": ["reason"],
                "additionalProperties": False,
            },
        },
    },
]

# Offered only with ROUTER_ROSTER=shortlist, where some agents are not in <active_agents>
SEARCH_AGENTS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_agents",
        "description": "Search all existing execution agents, including those not shown in <active_agents>. Read-only. If a request may continue earlier work and no listed agent fits, call this before creating a new agent with send_message_to_agent. Returns up to 5 agents with their name, purpose and status.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Keywords for the earlier work, such as people, subjects and places. Include synonyms.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}

_EXECUTION_BATCH_MANAGER = ExecutionBatchManager()


# Create or reuse execution agent and dispatch instructions asynchronously
def send_message_to_agent(
    agent_name: str, instructions: str, *, tool_call_id: Optional[str] = None
) -> ToolResult:
    """Send instructions to an execution agent (``tool_call_id`` is only traced)."""
    if not isinstance(instructions, str):
        raise TypeError("instructions must be text")  # the router is told, and can correct it
    roster = get_agent_roster()
    roster.load()
    existing_agents = roster.get_agents()
    requested_name = agent_name
    stored_name = roster.find_agent(requested_name)
    is_new = stored_name is None
    agent_name = requested_name if is_new else stored_name  # everything below uses the stored spelling

    logs = get_execution_agent_logs()
    trace_info: Optional[Dict[str, Any]] = None
    with tracing_only():
        similar_name = find_similar_name(agent_name, existing_agents) if is_new else None
        trace_info = {
            "tool_call_id": tool_call_id,
            "requested_name": requested_name,
            "resolved_agent": agent_name,
            "decision": "create" if is_new else "reuse",
            "roster_size": len(existing_agents),
            # 1-based place in the whole roster; None for a new agent.
            "roster_position": None if is_new else existing_agents.index(agent_name) + 1,
            "flag_possible_duplicate": similar_name is not None,
            "similar_existing_name": similar_name,
            "ids_passed": ids_in_text(instructions),
            "instructions_tokens_est": estimate_tokens(instructions),
        }
    run_info = {
        "tool_call_id": tool_call_id,
        "is_new_agent": is_new,
        "prior_requests": logs.count_requests(agent_name),
    }

    if is_new:
        roster.add_agent(agent_name)

    logs.record_request(agent_name, instructions)

    action = "Created" if is_new else "Reused"
    logger.info(f"{action} agent: {agent_name}")

    async def _execute_async() -> None:
        try:
            result = await _EXECUTION_BATCH_MANAGER.execute_agent(
                agent_name, instructions, dispatch_info=run_info, queued_at=queued_at, turn_id=turn_id
            )
            status = "SUCCESS" if result.success else "FAILED"
            logger.info(f"Agent '{agent_name}' completed: {status}")
        except Exception as exc:  # pragma: no cover - defensive
            logger.error(f"Agent '{agent_name}' failed: {str(exc)}")

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        logger.error("No running event loop available for async execution")
        return ToolResult(success=False, payload={"error": "No event loop available"})

    queued_at = time.monotonic()
    turn_id = start_turn_work()  # before the task starts, so the turn cannot look finished
    loop.create_task(_execute_async())

    return ToolResult(
        success=True,
        payload={
            "status": "submitted",
            "agent_name": agent_name,
            "new_agent_created": is_new,
        },
        trace_info=trace_info,
    )


# Send immediate message to user and record in conversation history
def send_message_to_user(message: str) -> ToolResult:
    """Record a user-visible reply in the conversation log."""
    log = get_conversation_log()
    log.record_reply(message)

    return ToolResult(
        success=True,
        payload={"status": "delivered"},
        user_message=message,
        recorded_reply=True,
    )


# Format and record email draft for user review
def send_draft(
    to: str,
    subject: str,
    body: str,
) -> ToolResult:
    """Record a draft update in the conversation log for the interaction agent."""
    log = get_conversation_log()

    message = f"To: {to}\nSubject: {subject}\n\n{body}"

    log.record_reply(message)
    logger.info(f"Draft recorded for: {to}")

    return ToolResult(
        success=True,
        payload={
            "status": "draft_recorded",
            "to": to,
            "subject": subject,
        },
        recorded_reply=True,
        draft_shown=True,
    )


# Record silent wait state to avoid duplicate responses
def wait(reason: str) -> ToolResult:
    """Wait silently and add a wait log entry that is not visible to the user."""
    log = get_conversation_log()
    
    # Record a dedicated wait entry so the UI knows to ignore it
    log.record_wait(reason)
    

    return ToolResult(
        success=True,
        payload={
            "status": "waiting",
            "reason": reason,
        },
        recorded_reply=True,
    )


# Look through every agent, for one the short list left out
def search_agents(query: str) -> ToolResult:
    """Return the agents that best match ``query``."""
    if not isinstance(query, str) or not query.strip():
        return ToolResult(success=False, payload={"error": "query must not be empty"})
    cards, method = search_cards(query)
    return ToolResult(
        success=True, payload={"agents": [asdict(card) for card in cards]}, trace_info={"search_method": method}
    )


# Tracing only: what a search found, told apart from one that failed
def describe_search(result: ToolResult) -> Dict[str, Any]:
    """Names only: an agent's purpose and status are private text, and so is the query."""
    found = [agent["name"] for agent in result.payload["agents"]] if result.success else []
    method = (result.trace_info or {}).get("search_method") if result.success else None
    return {"success": result.success, "agents_found": found, "search_method": method}


# Tracing only: how the router could know the agent it chose
def chosen_agent_seen(
    agent_name: str, is_new: bool, *, listed: Iterable[str], found: Iterable[str], created: Iterable[str]
) -> str:
    """``listed``, ``found`` by a search and ``created`` are the names the router had seen when it chose."""
    if is_new:
        return "new_agent"
    slug = agent_slug(agent_name)  # the router may spell a name its own way
    for seen, names in (("listed", listed), ("found_by_search", found), ("created_this_turn", created)):
        if slug in map(agent_slug, names):
            return seen
    return "never_shown"


def search_is_offered() -> bool:
    return get_settings().router_roster == "shortlist"


# Return predefined tool schemas for LLM function calling
def get_tool_schemas():
    """Return OpenAI-compatible tool schemas."""
    return [*TOOL_SCHEMAS, SEARCH_AGENTS_SCHEMA] if search_is_offered() else TOOL_SCHEMAS


# Route tool calls to appropriate handlers with argument validation and error handling
def handle_tool_call(name: str, arguments: Any, tool_call_id: Optional[str] = None) -> ToolResult:
    """Handle tool calls from interaction agent."""
    try:
        if isinstance(arguments, str):
            args = json.loads(arguments) if arguments.strip() else {}
        elif isinstance(arguments, dict):
            args = arguments
        else:
            return ToolResult(success=False, payload={"error": "Invalid arguments format"})

        if name == "send_message_to_agent":
            return send_message_to_agent(**args, tool_call_id=tool_call_id)
        if name == "send_message_to_user":
            return send_message_to_user(**args)
        if name == "send_draft":
            return send_draft(**args)
        if name == "wait":
            return wait(**args)
        if name == "search_agents" and search_is_offered():
            return search_agents(**args)

        logger.warning("unexpected tool", extra={"tool": name})
        return ToolResult(success=False, payload={"error": f"Unknown tool: {name}"})
    except json.JSONDecodeError:
        return ToolResult(success=False, payload={"error": "Invalid JSON"})
    except TypeError as exc:
        return ToolResult(success=False, payload={"error": f"Missing required arguments: {exc}"})
    except Exception as exc:  # pragma: no cover - defensive
        logger.error("tool call failed", extra={"tool": name, "error": str(exc)})
        return ToolResult(success=False, payload={"error": "Failed to execute"})


# Parse and validate tool arguments from various formats (dict, JSON string, etc.)
def parse_tool_arguments(raw_arguments: Any) -> Tuple[Dict[str, Any], Optional[str]]:
    """Convert tool arguments into a dictionary, reporting errors."""

    if raw_arguments is None:
        return {}, None

    if isinstance(raw_arguments, dict):
        return raw_arguments, None

    if isinstance(raw_arguments, str):
        if not raw_arguments.strip():
            return {}, None
        try:
            parsed = json.loads(raw_arguments)
        except json.JSONDecodeError as exc:
            return {}, f"invalid json: {exc}"
        if isinstance(parsed, dict):
            return parsed, None
        return {}, "decoded arguments were not an object"

    return {}, f"unsupported argument type: {type(raw_arguments).__name__}"


# Format tool execution results into JSON for LLM consumption
def format_tool_result(name: str, arguments: Dict[str, Any], result: ToolResult) -> str:
    """Render a tool execution result back to the LLM."""

    payload: Dict[str, Any] = {
        "tool": name,
        "status": "success" if result.success else "error",
        "arguments": {key: value for key, value in arguments.items() if key != "__invalid_arguments__"},
    }

    if result.payload is not None:
        key = "result" if result.success else "error"
        payload[key] = result.payload

    try:
        return json.dumps(payload, default=str)
    except TypeError:
        return repr(payload)
