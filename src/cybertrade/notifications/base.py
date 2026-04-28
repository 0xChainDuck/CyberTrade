from __future__ import annotations

from abc import ABC, abstractmethod

from cybertrade.types import Signal


class Notifier(ABC):
    @abstractmethod
    async def notify(self, signal: Signal) -> None:
        """Send a strategy signal."""
