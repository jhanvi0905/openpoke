"""What the LLM client puts in the request body."""

import asyncio

import httpx
import pytest

from server.openrouter_client import request_chat_completion


@pytest.mark.parametrize(
    "options, expected",
    [
        ({}, {}),
        ({"temperature": 0}, {"temperature": 0}),
        ({"reasoning_effort": "low"}, {"reasoning_effort": "low"}),
    ],
)
def test_optional_settings_are_sent_only_when_given(monkeypatch, options, expected):
    bodies = []

    async def post(self, url, *, json, **_):
        bodies.append(json)
        return httpx.Response(200, json={"choices": []}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    asyncio.run(request_chat_completion(model="m", messages=[], api_key="test-key", **options))
    assert bodies == [{"model": "m", "messages": [], "stream": False, **expected}]
