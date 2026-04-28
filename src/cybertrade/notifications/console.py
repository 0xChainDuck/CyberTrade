from __future__ import annotations

from rich.console import Console

from cybertrade.notifications.base import Notifier
from cybertrade.types import Signal


class ConsoleNotifier(Notifier):
    def __init__(self) -> None:
        self.console = Console()

    async def notify(self, signal: Signal) -> None:
        self.console.print(
            f"[bold]{signal.timestamp:%Y-%m-%d %H:%M}[/bold] "
            f"{signal.symbol} {signal.timeframe} [{signal.side}] "
            f"{signal.strategy}: {signal.reason} @ {signal.price:.6g} "
            f"confidence={signal.confidence:.2f}"
        )
