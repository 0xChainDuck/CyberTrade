from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from cybertrade.types import Signal, StrategyContext


@dataclass
class Strategy(ABC):
    name: str
    parameters: dict[str, Any] = field(default_factory=dict)

    @abstractmethod
    def evaluate(self, context: StrategyContext) -> list[Signal]:
        """Return signals for the latest bar in the strategy context."""
