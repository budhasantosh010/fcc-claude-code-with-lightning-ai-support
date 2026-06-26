"""Lightning AI provider implementation (OpenAI-compatible chat completions)."""

from __future__ import annotations

from typing import Any

from loguru import logger

from providers.base import ProviderConfig
from providers.defaults import LIGHTNING_DEFAULT_BASE
from providers.transports.openai_chat import OpenAIChatTransport

from .request import build_request_body


class LightningProvider(OpenAIChatTransport):
    """Lightning AI provider using ``https://lightning.ai/api/v1/chat/completions``."""

    def __init__(self, config: ProviderConfig):
        super().__init__(
            config,
            provider_name="LIGHTNING",
            base_url=config.base_url or LIGHTNING_DEFAULT_BASE,
            api_key=config.api_key,
        )

    def _build_request_body(
        self, request: Any, thinking_enabled: bool | None = None
    ) -> dict:
        return build_request_body(
            request,
            thinking_enabled=self._is_thinking_enabled(request, thinking_enabled),
        )

    async def list_model_ids(self) -> frozenset[str]:
        try:
            return await super().list_model_ids()
        except Exception as exc:
            logger.warning(
                "LIGHTNING_MODELS: upstream model list failed; using fallback: {}",
                type(exc).__name__,
            )
            return frozenset({"anthropic/claude-opus-4-8"})
