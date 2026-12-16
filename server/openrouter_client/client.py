from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import httpx

from ..config import get_settings
from ..observability import (
    content_if_enabled,
    cost_from_response,
    error_fields,
    helper_labels,
    prompt_version as _prompt_version,
    traced_observation,
    usage_from_response,
)

OpenRouterBaseURL = get_settings().openrouter_base_url
DEFAULT_TIMEOUT_SECONDS = 60.0


class OpenRouterError(RuntimeError):
    """Raised when the OpenRouter API returns an error response."""


def _headers(*, api_key: Optional[str] = None) -> Dict[str, str]:
    settings = get_settings()
    key = (api_key or settings.openrouter_api_key or "").strip()
    if not key:
        raise OpenRouterError("Missing OpenRouter API key")

    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    return headers


def _build_messages(messages: List[Dict[str, str]], system: Optional[str]) -> List[Dict[str, str]]:
    if system:
        return [{"role": "system", "content": system}, *messages]
    return messages


def _handle_response_error(exc: httpx.HTTPStatusError) -> None:
    response = exc.response
    detail: str
    try:
        payload = response.json()
        detail = payload.get("error") or payload.get("message") or json.dumps(payload)
    except Exception:
        detail = response.text
    raise OpenRouterError(f"OpenRouter request failed ({response.status_code}): {detail}") from exc


async def request_chat_completion(
    *,
    model: str,
    messages: List[Dict[str, str]],
    system: Optional[str] = None,
    api_key: Optional[str] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    base_url: str = OpenRouterBaseURL,
    observation_name: str = "chat-completion",
    prompt_cache_key: Optional[str] = None,
    prompt_version: Optional[str] = None,
    trace_metadata: Optional[Dict[str, Any]] = None,
    temperature: Optional[float] = None,
    reasoning_effort: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """Request a chat completion and return the raw JSON payload.

    Each call is recorded as a Langfuse ``generation`` (model, token usage incl.
    cached and reasoning buckets, latency, errors). Prompt and completion text
    are only sent when ``OPENPOKE_TRACE_CONTENT`` is opted in.

    ``prompt_version`` is the observation ``version`` (filterable in evals and
    dashboards). It defaults to a hash of ``system``; pass it explicitly when the
    system prompt embeds per-run data (history, a date, an agent name) so the
    version stays stable. ``trace_metadata`` is recorded on the generation only;
    it is never sent to the provider.

    ``prompt_cache_key`` groups requests that share a prompt prefix. The
    provider only reuses a cached prefix across differing requests when they
    carry the same key (measured: 0 vs ~7.7k cached tokens on a 7.8k prompt).

    ``temperature`` is for evals; the app leaves it unset, so the provider's default applies.
    ``reasoning_effort`` is sent only when given. Check the model first: on some
    models (e.g. Claude Sonnet 4.5/4.6 via OpenRouter) any effort turns thinking on.
    """

    version = prompt_version or (_prompt_version(system) if system else None)
    with traced_observation(
        name=observation_name,
        as_type="generation",
        model=model,
        version=version,
        input=content_if_enabled(_build_messages(messages, system)),
        metadata={
            "requested_model": model,
            "message_count": len(messages),
            "tool_count": len(tools or []),
            "prompt_cache_key": prompt_cache_key,
            "prompt_version": version,
            "reasoning_effort": reasoning_effort,
            **helper_labels.get(),
            **(trace_metadata or {}),
        },
    ) as generation:
        response = await _post_chat_completion(
            model=model,
            messages=messages,
            system=system,
            api_key=api_key,
            tools=tools,
            base_url=base_url,
            prompt_cache_key=prompt_cache_key,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            timeout=timeout,
        )
        usage = usage_from_response(response)
        choice = (response.get("choices") or [{}])[0] or {}
        finish_reason = choice.get("finish_reason")
        message = choice.get("message") or {}
        requested = _requested_tool_names(message)
        call_ids = [str((call or {}).get("id") or "") for call in message.get("tool_calls") or []]
        decision = {
            "tool_calls_requested": requested,
            "tool_call_ids": call_ids,
            "finish_reason": finish_reason,
        }
        # Providers can answer HTTP 200 with an error, or with no message at all.
        provider_error = response.get("error") or choice.get("error")
        if provider_error:
            failure = f"LLM response contained an error: {provider_error}"
        else:
            failure = None if message else "LLM response did not include an assistant message"
        generation.update(
            model=response.get("model"),
            usage_details=usage,
            cost_details=cost_from_response(response),
            # Which tools the model chose (names + call IDs; arguments and text stay
            # off the trace unless content capture is opted in).
            output=content_if_enabled(message) or decision,
            metadata={
                **decision,
                "usage_reported": usage is not None,
            },
            level="WARNING" if finish_reason == "length" else None,
            status_message="completion truncated (finish_reason=length)" if finish_reason == "length" else None,
        )
        generation.update(**error_fields(failure))
        return response


def _requested_tool_names(message: Dict[str, Any]) -> List[str]:
    names: List[str] = []
    for call in message.get("tool_calls") or []:
        name = ((call or {}).get("function") or {}).get("name")
        if isinstance(name, str) and name:
            names.append(name)
    return names


async def _post_chat_completion(
    *,
    model: str,
    messages: List[Dict[str, str]],
    system: Optional[str],
    api_key: Optional[str],
    tools: Optional[List[Dict[str, Any]]],
    base_url: str,
    prompt_cache_key: Optional[str] = None,
    temperature: Optional[float] = None,
    reasoning_effort: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """Send the HTTP request and return the raw JSON payload."""

    payload: Dict[str, object] = {
        "model": model,
        "messages": _build_messages(messages, system),
        "stream": False,
    }
    if tools:
        payload["tools"] = tools
    if prompt_cache_key:
        payload["prompt_cache_key"] = prompt_cache_key
    if temperature is not None:
        payload["temperature"] = temperature
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort

    url = f"{base_url.rstrip('/')}/chat/completions"

    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(
                url,
                headers=_headers(api_key=api_key),
                json=payload,
                timeout=timeout,
            )
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                _handle_response_error(exc)
            return response.json()
        except httpx.HTTPStatusError as exc:  # pragma: no cover - handled above
            _handle_response_error(exc)
        except httpx.HTTPError as exc:
            raise OpenRouterError(f"OpenRouter request failed: {exc}") from exc

    raise OpenRouterError("OpenRouter request failed: unknown error")


__all__ = ["OpenRouterError", "request_chat_completion", "OpenRouterBaseURL"]
