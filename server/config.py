"""Simplified configuration management."""

import os
from functools import lru_cache
from pathlib import Path
from typing import List, Literal, Optional, get_args

from pydantic import BaseModel, Field

from .logging_config import logger


def _load_env_file() -> None:
    """Load .env from root directory if present."""
    env_path = Path(__file__).parent.parent / ".env"
    if not env_path.is_file():
        return
    try:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                key, value = stripped.split("=", 1)
                key, value = key.strip(), value.strip().strip("'\"")
                if key and value and key not in os.environ:
                    os.environ[key] = value
    except Exception:
        pass


_load_env_file()


# Where runtime state lives. Overridable so tests never touch the real data.
DATA_DIR = Path(os.getenv("OPENPOKE_DATA_DIR") or Path(__file__).resolve().parent / "data")

DEFAULT_APP_NAME = "OpenPoke Server"
DEFAULT_APP_VERSION = "0.3.0"


def _env_int(name: str, fallback: int) -> int:
    try:
        return int(os.getenv(name, str(fallback)))
    except (TypeError, ValueError):
        return fallback


def _env_flag(name: str) -> bool:
    return (os.getenv(name) or "").strip().lower() in {"1", "true", "yes", "on"}


def _router_roster() -> str:
    """How the interaction agent sees the roster: every name, or a short list plus a search tool."""
    value = (os.getenv("ROUTER_ROSTER") or "shortlist").strip().lower()
    if value not in {"full", "shortlist"}:
        logger.warning(f"Unknown ROUTER_ROSTER '{value}'; using 'full'")
        return "full"
    return value


# How agents are ranked for a message or a search: by words, by meaning, or both (see ADR 3).
SearchMethod = Literal["bm25", "embedding", "hybrid"]
SEARCH_METHODS: tuple[SearchMethod, ...] = get_args(SearchMethod)


def _router_search() -> SearchMethod:
    value = (os.getenv("ROUTER_SEARCH") or "embedding").strip().lower()
    for method in SEARCH_METHODS:
        if value == method:
            return method
    logger.warning(f"Unknown ROUTER_SEARCH '{value}'; using 'bm25'")
    return "bm25"


_INTERACTION_MODEL = os.getenv("OPENPOKE_INTERACTION_MODEL") or "anthropic/claude-sonnet-4"
# Every other LLM call: execution agents, email search, summaries, importance checks.
_EXECUTION_MODEL = os.getenv("OPENPOKE_EXECUTION_MODEL") or "anthropic/claude-sonnet-4"


class Settings(BaseModel):
    """Application settings with lightweight env fallbacks."""

    # App metadata
    app_name: str = Field(default=DEFAULT_APP_NAME)
    app_version: str = Field(default=DEFAULT_APP_VERSION)

    # Server runtime
    server_host: str = Field(default=os.getenv("OPENPOKE_HOST", "0.0.0.0"))
    server_port: int = Field(default=_env_int("OPENPOKE_PORT", 8001))

    # LLM provider (any OpenAI-compatible API) and model selection
    openrouter_base_url: str = Field(default=os.getenv("OPENROUTER_BASE_URL") or "https://openrouter.ai/api/v1")
    interaction_agent_model: str = Field(default=_INTERACTION_MODEL)
    execution_agent_model: str = Field(default=_EXECUTION_MODEL)
    execution_agent_search_model: str = Field(default=_EXECUTION_MODEL)
    summarizer_model: str = Field(default=_EXECUTION_MODEL)
    email_classifier_model: str = Field(default=_EXECUTION_MODEL)

    # Credentials / integrations
    openrouter_api_key: Optional[str] = Field(default=os.getenv("OPENROUTER_API_KEY"))
    composio_gmail_auth_config_id: Optional[str] = Field(default=os.getenv("COMPOSIO_GMAIL_AUTH_CONFIG_ID"))
    composio_api_key: Optional[str] = Field(default=os.getenv("COMPOSIO_API_KEY"))

    # Test runs: only Gmail reads and drafts are real; sends report success but go nowhere.
    # Anything but a clear "off" blocks, so a typo can never let real emails out.
    block_sends: bool = Field(
        default=(os.getenv("OPENPOKE_BLOCK_SENDS") or "0").strip().lower() not in {"0", "false", "no", "off"}
    )

    # What the interaction agent sees of the agent roster: "full" or "shortlist"
    router_roster: str = Field(default=_router_roster())
    # How the short list's matches and search_agents rank agents: "bm25", "embedding" or "hybrid"
    router_search: SearchMethod = Field(default=_router_search())

    # HTTP behaviour
    cors_allow_origins_raw: str = Field(default=os.getenv("OPENPOKE_CORS_ALLOW_ORIGINS", "*"))
    enable_docs: bool = Field(default=os.getenv("OPENPOKE_ENABLE_DOCS", "1") != "0")
    docs_url: Optional[str] = Field(default=os.getenv("OPENPOKE_DOCS_URL", "/docs"))

    # Tracing: also send prompts, replies and tool payloads (ignored in production)
    trace_content: bool = Field(default=_env_flag("OPENPOKE_TRACE_CONTENT"))

    # Version of the code or prompts under test; labels every trace
    variant: str = Field(default=os.getenv("OPENPOKE_VARIANT") or "baseline")
    # Which repeat of a test run this is, and the test data it used; tagged on every trace when set
    repeat: Optional[str] = Field(default=os.getenv("OPENPOKE_REPEAT") or None)
    seed: Optional[str] = Field(default=os.getenv("OPENPOKE_SEED") or None)

    # Summarisation controls
    conversation_summary_threshold: int = Field(default=100)
    conversation_summary_tail_size: int = Field(default=10)
    summarizer_timeout_seconds: float = Field(default=180.0)
    # Unset sends no effort, so the model's default applies. See request_chat_completion before setting it.
    summarizer_reasoning_effort: Optional[str] = Field(
        default=os.getenv("OPENPOKE_SUMMARIZER_REASONING_EFFORT") or None
    )

    @property
    def cors_allow_origins(self) -> List[str]:
        """Parse CORS origins from comma-separated string."""
        if self.cors_allow_origins_raw.strip() in {"", "*"}:
            return ["*"]
        return [origin.strip() for origin in self.cors_allow_origins_raw.split(",") if origin.strip()]

    @property
    def resolved_docs_url(self) -> Optional[str]:
        """Return documentation URL when docs are enabled."""
        return (self.docs_url or "/docs") if self.enable_docs else None

    @property
    def conversation_history_cap(self) -> int:
        return self.conversation_summary_threshold + max(self.conversation_summary_tail_size, 0)

    @property
    def summarization_enabled(self) -> bool:
        """Flag indicating conversation summarisation is active."""
        return self.conversation_summary_threshold > 0


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
