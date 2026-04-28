from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field


class SignalSide(StrEnum):
    LONG = "long"
    SHORT = "short"
    WATCH = "watch"
    EXIT = "exit"


class OrderIntent(StrEnum):
    NONE = "none"
    OPEN = "open"
    CLOSE = "close"
    REDUCE = "reduce"


class Signal(BaseModel):
    strategy: str
    symbol: str
    timeframe: str
    side: SignalSide
    reason: str
    confidence: float = Field(ge=0, le=1)
    price: float
    timestamp: datetime
    intent: OrderIntent = OrderIntent.NONE
    metadata: dict[str, Any] = Field(default_factory=dict)


class Trade(BaseModel):
    symbol: str
    side: SignalSide
    entry_time: datetime
    entry_price: float
    exit_time: datetime | None = None
    exit_price: float | None = None
    size: float = 1.0
    fees: float = 0.0
    reason: str = ""
    exit_reason: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_open(self) -> bool:
        return self.exit_time is None

    @property
    def pnl(self) -> float:
        if self.exit_price is None:
            return 0.0
        direction = 1 if self.side == SignalSide.LONG else -1
        return (self.exit_price - self.entry_price) * direction * self.size - self.fees


class BacktestResult(BaseModel):
    strategy: str
    symbol: str
    timeframe: str
    total_return: float
    max_drawdown: float
    win_rate: float
    trades: list[Trade]
    signals: list[Signal]


@dataclass(frozen=True)
class StrategyContext:
    symbol: str
    timeframe: str
    frame: pd.DataFrame
    indicators: pd.DataFrame = field(default_factory=pd.DataFrame)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MarketSubscription:
    symbol: str
    timeframe: str
    limit: int = 300
