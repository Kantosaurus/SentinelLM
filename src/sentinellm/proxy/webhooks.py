"""Asynchronous webhook emitter for ASP messages."""

from __future__ import annotations

import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_WEBHOOK_TIMEOUT = 5.0


class WebhookEmitter:
    """Fire-and-forget webhook poster for threat reports."""

    def __init__(self, urls: list[str], key_store: Any) -> None:
        self._urls = list(urls)
        self._key_store = key_store

    async def emit(self, message: dict[str, Any]) -> None:
        """POST *message* to every configured webhook URL."""
        if not self._urls:
            return

        async with httpx.AsyncClient(timeout=_WEBHOOK_TIMEOUT) as client:
            for url in self._urls:
                try:
                    resp = await client.post(url, json=message, headers={"Content-Type": "application/json"})
                    logger.info("Webhook POST to %s returned %d", url, resp.status_code)
                except httpx.TimeoutException:
                    logger.warning("Webhook POST to %s timed out", url)
                except Exception:
                    logger.exception("Webhook POST to %s failed", url)
