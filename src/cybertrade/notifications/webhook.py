from __future__ import annotations

import httpx

from cybertrade.notifications.base import Notifier
from cybertrade.types import Signal


class WebhookNotifier(Notifier):
    def __init__(self, url: str) -> None:
        self.url = url

    async def notify(self, signal: Signal) -> None:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.post(self.url, json=signal.model_dump(mode="json"))
            response.raise_for_status()
