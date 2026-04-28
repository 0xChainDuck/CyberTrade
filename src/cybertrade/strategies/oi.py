from __future__ import annotations

import pandas as pd

from cybertrade.indicators import rolling_zscore
from cybertrade.strategies.base import Strategy
from cybertrade.types import Signal, SignalSide, StrategyContext


class OiAnomalyStrategy(Strategy):
    def __init__(self, **parameters: object) -> None:
        super().__init__(name="oi_anomaly", parameters=parameters)

    def evaluate(self, context: StrategyContext) -> list[Signal]:
        frame = context.frame.copy()
        oi_column = str(self.parameters.get("oi_column", "open_interest"))
        z_threshold = float(self.parameters.get("z_threshold", 2.5))
        if oi_column not in frame.columns or len(frame) < 60:
            return []

        frame["oi_zscore"] = rolling_zscore(frame[oi_column], int(self.parameters.get("window", 50)))
        latest = frame.iloc[-1]
        if pd.isna(latest["oi_zscore"]):
            return []
        price_change = latest["close"] / frame["close"].iloc[-6] - 1
        oi_change = latest[oi_column] / frame[oi_column].iloc[-6] - 1
        if latest["oi_zscore"] >= z_threshold and oi_change > 0:
            side = SignalSide.WATCH
            reason = "Open interest anomaly; watch for dealer activity"
            if price_change > 0.015:
                reason = "Open interest anomaly with price strength"
            if price_change < -0.015:
                reason = "Open interest anomaly with price weakness"
            return [
                Signal(
                    strategy=self.name,
                    symbol=context.symbol,
                    timeframe=context.timeframe,
                    side=side,
                    reason=reason,
                    confidence=min(0.9, 0.55 + float(latest["oi_zscore"]) / 10),
                    price=float(latest["close"]),
                    timestamp=frame.index[-1].to_pydatetime(),
                    metadata={
                        "oi_zscore": float(latest["oi_zscore"]),
                        "oi_change_6bars": float(oi_change),
                        "price_change_6bars": float(price_change),
                    },
                )
            ]
        return []
