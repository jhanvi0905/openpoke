"""Execution Agent implementation."""

from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from ...services.execution import get_execution_agent_logs
from ...services.execution.log_store import format_entries
from ...logging_config import logger
from ...observability import prompt_version


# Load system prompt template from file
_prompt_path = Path(__file__).parent / "system_prompt.md"
if _prompt_path.exists():
    SYSTEM_PROMPT_TEMPLATE = _prompt_path.read_text(encoding="utf-8").strip()
else:
    # Placeholder template - you'll replace this with actual instructions
    SYSTEM_PROMPT_TEMPLATE = """You are an execution agent responsible for completing specific tasks using available tools.

Agent Name: {agent_name}
Purpose: {agent_purpose}

Instructions:
[TO BE FILLED IN BY USER]

You have access to Gmail tools to help complete your tasks. When given instructions:
1. Analyze what needs to be done
2. Use the appropriate tools to complete the task
3. Provide clear status updates on your actions

Be thorough, accurate, and efficient in your execution."""

# Turns shown in full; older ones become a one-line note, so the prompt stops
# growing. No real agent has passed 6 past requests (ADR 4).
RECENT_TURNS = 10

# Hash of the template, so every agent shares a version until the wording changes.
PROMPT_VERSION = prompt_version(SYSTEM_PROMPT_TEMPLATE)


class ExecutionAgent:
    """Manages state and history for an execution agent."""

    def __init__(self, name: str):
        """
        Initialize an execution agent.

        Args:
            name: Human-readable agent name (e.g., 'conversation with keith')
        """
        self.name = name
        self._log_store = get_execution_agent_logs()

    # Generate system prompt template with agent name and purpose derived from name
    def build_system_prompt(self) -> str:
        """Build the system prompt for this agent."""
        agent_purpose = f"Handle tasks related to: {self.name}"

        return SYSTEM_PROMPT_TEMPLATE.format(
            agent_name=self.name,
            agent_purpose=agent_purpose
        )

    # Combine base system prompt with this agent's past turns
    def build_system_prompt_with_history(self, current_request: str) -> str:
        """
        Build the system prompt with this agent's past turns.

        The app logs the current request before running it, but it is sent as the
        user message, so it is left out here.
        """
        base_prompt = self.build_system_prompt()
        turns = _split_turns(self._log_store.iter_entries(self.name))
        if turns and turns[-1] == [("agent_request", turns[-1][0][1], current_request)]:
            turns.pop()  # the current request, not yet answered
        if not turns:
            return base_prompt
        older, recent = turns[:-RECENT_TURNS], turns[-RECENT_TURNS:]
        history = format_entries(entry for turn in recent for entry in turn)
        if older:
            history = f"{_summarize(older)}\n\n{history}"
        return f"{base_prompt}\n\n# Execution History\n\n{history}"

    # Format current instruction as user message for LLM consumption
    def build_messages_for_llm(self, current_instruction: str) -> List[Dict[str, str]]:
        """
        Build message array for LLM call.

        Args:
            current_instruction: Current instruction from interaction agent

        Returns:
            List of messages in OpenRouter format
        """
        return [
            {"role": "user", "content": current_instruction}
        ]

    # Log the agent's final response to the execution log store
    def record_response(self, response: str) -> None:
        """Record agent's response to the log."""
        self._log_store.record_agent_response(self.name, response)

    # Log tool invocation and results with truncated content for readability
    def record_tool_execution(self, tool_name: str, arguments: str, result: str) -> None:
        """Record tool execution details."""
        self._log_store.record_action(self.name, f"Calling {tool_name} with: {arguments[:200]}")
        # Record the tool response
        self._log_store.record_tool_response(self.name, tool_name, result[:500])


def _split_turns(entries: Iterable[Tuple[str, str, str]]) -> List[List[Tuple[str, str, str]]]:
    """Group log entries into turns, each starting at a request."""
    turns: List[List[Tuple[str, str, str]]] = []
    for entry in entries:
        if entry[0] == "agent_request" or not turns:
            turns.append([])
        turns[-1].append(entry)
    return turns


def _summarize(turns: List[List[Tuple[str, str, str]]]) -> str:
    """Stands in for turns no longer shown: how many, since when, and the request that started the agent."""
    first = turns[0][0]
    return f"{len(turns)} earlier requests since {first[1]} are not shown. The first was:\n" + format_entries([first])
