from __future__ import annotations

import html

import httpx

from cybertrade.notifications.base import Notifier
from cybertrade.types import Signal


class TelegramNotifier(Notifier):
    def __init__(self, bot_token: str, chat_id: str) -> None:
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.api_url = f"https://api.telegram.org/bot{bot_token}/sendMessage"

    async def notify(self, signal: Signal) -> None:
        payload = {
            "chat_id": self.chat_id,
            "text": self._format_message(signal),
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.post(self.api_url, json=payload)
            response.raise_for_status()

    def _format_message(self, signal: Signal) -> str:
        metadata = "\n".join(
            f"{html.escape(str(key))}: <code>{html.escape(str(value))}</code>"
            for key, value in signal.metadata.items()
        )
        parts = [
            f"<b>{html.escape(signal.symbol)} {html.escape(signal.timeframe)}</b>",
            f"Strategy: <code>{html.escape(signal.strategy)}</code>",
            f"Side: <b>{html.escape(signal.side.value.upper())}</b>",
            f"Price: <code>{signal.price:.8g}</code>",
            f"Confidence: <code>{signal.confidence:.2f}</code>",
            f"Time: <code>{signal.timestamp:%Y-%m-%d %H:%M:%S %Z}</code>",
            f"Reason: {html.escape(signal.reason)}",
        ]
        if metadata:
            parts.append(f"\n<b>Metadata</b>\n{metadata}")
        return "\n".join(parts)
