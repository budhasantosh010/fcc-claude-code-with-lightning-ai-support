"""Request builder for Lightning AI (OpenAI-compatible chat completions)."""

from __future__ import annotations

from typing import Any

from loguru import logger

from core.anthropic import ReasoningReplayMode, build_base_request_body
from core.anthropic.conversion import OpenAIConversionError
from providers.exceptions import InvalidRequestError

_UNSUPPORTED_TOP_KEYS = frozenset({
    "logprobs",
    "logit_bias",
    "top_logprobs",
})


def _strip_unsupported_body_keys(body: dict[str, Any]) -> None:
    for key in _UNSUPPORTED_TOP_KEYS:
        body.pop(key, None)


def build_request_body(request_data: Any, *, thinking_enabled: bool) -> dict:
    """Build OpenAI-format request body from an Anthropic request for Lightning AI."""
    logger.debug(
        "LIGHTNING_REQUEST: conversion start model={} msgs={}",
        getattr(request_data, "model", "?"),
        len(getattr(request_data, "messages", [])),
    )

    try:
        body = build_base_request_body(
            request_data,
            reasoning_replay=(
                ReasoningReplayMode.REASONING_CONTENT
                if thinking_enabled
                else ReasoningReplayMode.DISABLED
            ),
        )
    except OpenAIConversionError as exc:
        raise InvalidRequestError(str(exc)) from exc

    _strip_unsupported_body_keys(body)
    body.pop("extra_body", None)

    logger.debug(
        "LIGHTNING_REQUEST: conversion done model={} msgs={} tools={}",
        body.get("model"),
        len(body.get("messages", [])),
        len(body.get("tools", [])),
    )

    return body
