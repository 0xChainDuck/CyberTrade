from __future__ import annotations

import pandas as pd

from cybertrade.backtest import BacktestEngine, MultiTimeframeBacktestEngine
from cybertrade.strategies.base import Strategy
from cybertrade.types import Signal, SignalSide, StrategyContext


class OneShotStrategy(Strategy):
    def __init__(self) -> None:
        super().__init__(name="one_shot")

    def evaluate(self, context: StrategyContext) -> list[Signal]:
        if len(context.frame) == 120:
            return [
                Signal(
                    strategy=self.name,
                    symbol=context.symbol,
                    timeframe=context.timeframe,
                    side=SignalSide.LONG,
                    reason="test entry",
                    confidence=1,
                    price=float(context.frame["close"].iloc[-1]),
                    timestamp=context.frame.index[-1].to_pydatetime(),
                )
            ]
        if len(context.frame) == 130:
            return [
                Signal(
                    strategy=self.name,
                    symbol=context.symbol,
                    timeframe=context.timeframe,
                    side=SignalSide.EXIT,
                    reason="test exit",
                    confidence=1,
                    price=float(context.frame["close"].iloc[-1]),
                    timestamp=context.frame.index[-1].to_pydatetime(),
                )
            ]
        return []


def test_backtest_engine_runs() -> None:
    index = pd.date_range("2026-01-01", periods=150, freq="h", tz="UTC")
    close = pd.Series(range(100, 250), dtype=float, index=index)
    frame = pd.DataFrame(
        {
            "open": close,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": 1000,
        },
        index=index,
    )

    result = BacktestEngine(OneShotStrategy(), "BTCUSDT", "1h").run(frame)

    assert len(result.trades) == 1
    assert result.total_return > 0


class PlannedShortStrategy(Strategy):
    def __init__(self) -> None:
        super().__init__(name="planned_short")

    def evaluate(self, context: StrategyContext) -> list[Signal]:
        if len(context.frame) == 120:
            return [
                Signal(
                    strategy=self.name,
                    symbol=context.symbol,
                    timeframe=context.timeframe,
                    side=SignalSide.SHORT,
                    reason="planned short",
                    confidence=1,
                    price=float(context.frame["close"].iloc[-1]),
                    timestamp=context.frame.index[-1].to_pydatetime(),
                    metadata={
                        "entry_limit": 101.0,
                        "entry_aggressive": 100.0,
                        "stop_loss": 105.0,
                        "take_profit_1": 95.0,
                    },
                )
            ]
        return []


def test_backtest_engine_fills_planned_limit_and_exits_at_take_profit() -> None:
    index = pd.date_range("2026-01-01", periods=123, freq="h", tz="UTC")
    close = pd.Series(100.0, index=index)
    high = pd.Series(100.5, index=index)
    low = pd.Series(99.5, index=index)
    high.iloc[120] = 101.5
    low.iloc[120] = 100.5
    close.iloc[120] = 101.0
    high.iloc[121] = 100.0
    low.iloc[121] = 94.0
    close.iloc[121] = 95.0
    frame = pd.DataFrame(
        {
            "open": close,
            "high": high,
            "low": low,
            "close": close,
            "volume": 1000,
        },
        index=index,
    )

    result = BacktestEngine(
        PlannedShortStrategy(),
        "BTCUSDT",
        "1h",
        leverage=3,
        position_fraction=0.5,
        target_number=1,
    ).run(frame)

    assert len(result.trades) == 1
    assert result.trades[0].entry_price == 101.0
    assert result.trades[0].exit_price == 95.0
    assert result.trades[0].exit_reason == "take_profit_1"
    assert result.total_return > 0


class TopSetupStrategy(Strategy):
    def __init__(self) -> None:
        super().__init__(name="top_setup")
        self.emitted = False

    def evaluate(self, context: StrategyContext) -> list[Signal]:
        if self.emitted:
            return []
        self.emitted = True
        return [
            Signal(
                strategy=self.name,
                symbol=context.symbol,
                timeframe=context.timeframe,
                side=SignalSide.WATCH,
                reason="higher timeframe top setup",
                confidence=0.85,
                price=float(context.frame["close"].iloc[-1]),
                timestamp=context.frame.index[-1].to_pydatetime(),
                metadata={
                    "divergence_kind": "test_top",
                    "top_zone_low": 100.0,
                    "top_zone_high": 110.0,
                    "current_peak_high": 110.0,
                },
            )
        ]


def test_multi_timeframe_backtest_waits_for_execution_trigger() -> None:
    setup_index = pd.date_range("2026-01-01", periods=20, freq="h", tz="UTC")
    setup_close = pd.Series(105.0, index=setup_index)
    setup_frame = pd.DataFrame(
        {
            "open": setup_close,
            "high": setup_close + 1,
            "low": setup_close - 1,
            "close": setup_close,
            "volume": 1000,
        },
        index=setup_index,
    )
    execution_index = pd.date_range("2026-01-01", periods=80, freq="15min", tz="UTC")
    execution_close = pd.Series([105.0] * 40 + [104.0, 103.0, 101.0, 98.0, 96.0] + [94.0] * 35, index=execution_index)
    execution_frame = pd.DataFrame(
        {
            "open": execution_close.shift().fillna(execution_close.iloc[0]),
            "high": execution_close + 0.4,
            "low": execution_close - 0.8,
            "close": execution_close,
            "volume": 1000,
        },
        index=execution_index,
    )

    result = MultiTimeframeBacktestEngine(
        TopSetupStrategy(),
        "BTCUSDT",
        setup_timeframe="1h",
        execution_timeframe="15m",
        warmup_bars=3,
        execution_warmup_bars=40,
        entry_mode="aggressive",
        target_number=1,
    ).run_multi(setup_frame, execution_frame)

    assert len(result.trades) == 1
    assert result.trades[0].side == SignalSide.SHORT
    assert result.trades[0].exit_reason == "take_profit_1"
    assert any(signal.metadata.get("execution_trigger") for signal in result.signals)
