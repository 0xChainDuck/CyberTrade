from __future__ import annotations

from cybertrade.indicators import moving_average
from cybertrade.strategies.base import Strategy
from cybertrade.types import Signal, SignalSide, StrategyContext


class MaPullbackLongStrategy(Strategy):
    def __init__(self, **parameters: object) -> None:
        super().__init__(name="ma_pullback_long", parameters=parameters)

    def evaluate(self, context: StrategyContext) -> list[Signal]:
        frame = context.frame.copy()
        fast = int(self.parameters.get("fast_ma", 20))
        slow = int(self.parameters.get("slow_ma", 60))
        tolerance = float(self.parameters.get("pullback_tolerance", 0.006))
        if len(frame) < slow + 5:
            return []

        frame["fast_ma"] = moving_average(frame["close"], fast)
        frame["slow_ma"] = moving_average(frame["close"], slow)
        latest = frame.iloc[-1]
        previous = frame.iloc[-2]
        trend_up = latest["fast_ma"] > latest["slow_ma"] and latest["slow_ma"] > frame["slow_ma"].iloc[-10]
        touched_fast_ma = latest["low"] <= latest["fast_ma"] * (1 + tolerance)
        reclaimed = latest["close"] > latest["fast_ma"] and previous["close"] <= previous["fast_ma"]

        if trend_up and touched_fast_ma and reclaimed:
            return [
                Signal(
                    strategy=self.name,
                    symbol=context.symbol,
                    timeframe=context.timeframe,
                    side=SignalSide.LONG,
                    reason="Uptrend pullback reclaimed fast moving average",
                    confidence=0.64,
                    price=float(latest["close"]),
                    timestamp=frame.index[-1].to_pydatetime(),
                    metadata={
                        "fast_ma": float(latest["fast_ma"]),
                        "slow_ma": float(latest["slow_ma"]),
                    },
                )
            ]
        return []
