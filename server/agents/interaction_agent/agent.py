"""Interaction agent helpers for prompt construction."""

from html import escape
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional

from ...observability import prompt_version
from ...services.execution import AgentCard, get_agent_roster, shortlist_agents
from .tools import search_is_offered

_prompt_path = Path(__file__).parent / "system_prompt.md"
SYSTEM_PROMPT = _prompt_path.read_text(encoding="utf-8").strip()
PROMPT_VERSION = prompt_version(SYSTEM_PROMPT)


# Load and return the pre-defined system prompt from markdown file
def build_system_prompt() -> str:
    """Return the static system prompt for the interaction agent."""
    return SYSTEM_PROMPT


# Build structured message with conversation history, active agents, and current turn
def prepare_message_with_history(
    latest_text: str,
    transcript: str,
    message_type: str = "user",
    active_agents: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Compose a message that bundles history, roster, and the latest turn.

    ``active_agents`` is the already rendered roster; it is loaded when omitted.
    """
    if active_agents is None:
        active_agents = render_active_agents(latest_text).text
    sections: List[str] = []

    sections.append(_render_conversation_history(transcript))
    sections.append(f"<active_agents>\n{active_agents}\n</active_agents>")
    sections.append(_render_current_turn(latest_text, message_type))

    content = "\n\n".join(sections)
    return [{"role": "user", "content": content}]


# Format conversation transcript into XML tags for LLM context
def _render_conversation_history(transcript: str) -> str:
    history = transcript.strip()
    if not history:
        history = "None"
    return f"<conversation_history>\n{history}\n</conversation_history>"


class ActiveAgents(NamedTuple):
    """The rendered list, the names of the agents it shows, and the method that ranked them (None: not ranked)."""

    text: str
    names: List[str]
    search_method: Optional[str] = None


# Format currently active execution agents into XML tags for LLM awareness
def render_active_agents(latest_text: str) -> ActiveAgents:
    """Render every agent's name, or only a short list chosen for ``latest_text`` (see ROUTER_ROSTER)."""
    roster = get_agent_roster()
    roster.load()
    agents = roster.get_agents()

    if not agents:
        return ActiveAgents("None", [])
    if search_is_offered():
        return _render_shortlist(latest_text)

    rendered: List[str] = []
    for agent_name in agents:
        name = escape(agent_name or "agent", quote=True)
        rendered.append(f'<agent name="{name}" />')

    return ActiveAgents("\n".join(rendered), agents)


def _render_shortlist(latest_text: str) -> ActiveAgents:
    cards, hidden, method = shortlist_agents(latest_text)
    lines = [_render_card(card) for card in cards]
    if hidden:
        lines.append(
            f"{hidden} more {'agent is' if hidden == 1 else 'agents are'} not shown. If this request may continue "
            "earlier work and no agent listed above fits, call search_agents before creating a new agent."
        )
    return ActiveAgents("\n".join(lines), [card.name for card in cards], method)


def _render_card(card: AgentCard) -> str:
    fields = {"name": card.name, "purpose": card.purpose, "status": card.status}
    attributes = " ".join(f'{key}="{_escape_attribute(value)}"' for key, value in fields.items() if value)
    return f"<agent {attributes} />"


def _escape_attribute(value: str) -> str:
    """Leaves apostrophes alone: they are safe inside double quotes, and escaping them makes the list a tenth longer."""
    return escape(value, quote=False).replace('"', "&quot;")


# Wrap the current message in appropriate XML tags based on sender type
def _render_current_turn(latest_text: str, message_type: str) -> str:
    tag = "new_agent_message" if message_type == "agent" else "new_user_message"
    body = latest_text.strip()
    return f"<{tag}>\n{body}\n</{tag}>"
