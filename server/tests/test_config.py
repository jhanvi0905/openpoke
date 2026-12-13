"""Provider settings come from the environment and default to OpenRouter."""

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PROVIDER_VARS = ("OPENROUTER_BASE_URL", "OPENPOKE_INTERACTION_MODEL", "OPENPOKE_EXECUTION_MODEL")

_SCRIPT = """
import asyncio, json
import httpx
from server.config import get_settings
from server.openrouter_client import request_chat_completion

urls = []
def handler(request):
    urls.append(str(request.url))
    return httpx.Response(200, json={"choices": []})
real_client = httpx.AsyncClient
httpx.AsyncClient = lambda: real_client(transport=httpx.MockTransport(handler))
asyncio.run(request_chat_completion(model="m", messages=[], api_key="k"))
s = get_settings()
print(json.dumps([urls[0], s.interaction_agent_model, s.execution_agent_model,
                  s.execution_agent_search_model, s.summarizer_model, s.email_classifier_model]))
"""


def _provider_settings(**env: str):
    """Start a fresh process, as the server does, because settings are read at import."""

    blank = {name: "" for name in PROVIDER_VARS}  # wins over the developer's .env
    done = subprocess.run(
        [sys.executable, "-c", _SCRIPT], cwd=REPO_ROOT, env={**os.environ, **blank, **env},
        capture_output=True, text=True, check=True,
    )
    return json.loads(done.stdout.splitlines()[-1])


def test_defaults_to_openrouter():
    url, *models = _provider_settings()
    assert url == "https://openrouter.ai/api/v1/chat/completions"
    assert models == ["anthropic/claude-sonnet-4"] * 5


def test_provider_can_be_set_from_the_environment():
    url, *models = _provider_settings(
        OPENROUTER_BASE_URL="https://llm.example/v1/",
        OPENPOKE_INTERACTION_MODEL="big",
        OPENPOKE_EXECUTION_MODEL="small",
    )
    assert url == "https://llm.example/v1/chat/completions"
    assert models == ["big", "small", "small", "small", "small"]
