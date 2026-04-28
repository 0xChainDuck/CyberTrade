from __future__ import annotations

from datetime import UTC, datetime

from cybertrade.notifications.telegram import TelegramNotifier
from cybertrade.types import Signal, SignalSide


def test_telegram_message_escapes_html() -> None:
    notifier = TelegramNotifier("token", "chat")
    signal = Signal(
        strategy="rsi_bearish_divergence",
        symbol="BTC<USDT>",
        timeframe="1h",
        side=SignalSide.SHORT,
        reason="price > high & rsi < high",
        confidence=0.7,
        price=100.123456,
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        metadata={"note": "A&B"},
    )

    message = notifier._format_message(signal)

    assert "BTC&lt;USDT&gt;" in message
    assert "price &gt; high &amp; rsi &lt; high" in message
    assert "A&amp;B" in message
