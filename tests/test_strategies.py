from __future__ import annotations

import pandas as pd
from pytest import MonkeyPatch

from cybertrade.strategies import build_strategy, list_strategies
from cybertrade.strategies.divergence import RsiBearishDivergenceStrategy
from cybertrade.strategies.macd_kdj import MacdKdjResonanceStrategy
from cybertrade.types import SignalSide, StrategyContext


def _frame(length: int = 180) -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=length, freq="h", tz="UTC")
    close = pd.Series(range(100, 100 + length), dtype=float, index=index)
    return pd.DataFrame(
        {
            "open": close - 0.5,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": 1000,
            "open_interest": 50_000,
        },
        index=index,
    )


def _top_model_frame() -> pd.DataFrame:
    prices: list[float] = []
    price = 100.0
    for _ in range(80):
        price += 0.45
        prices.append(price)
    for _ in range(8):
        price += 2.0
        prices.append(price)
    for _ in range(12):
        price -= 1.0
        prices.append(price)
    for _ in range(16):
        price += 1.0
        prices.append(price)
    prices.append(prices[-1] + 2.5)
    for step in [-1.5, -2.0, -2.2, -2.5, -1.5, -1.0]:
        prices.append(prices[-1] + step)
    for step in [1.0, 0.7, -0.8, -1.5, -2.0, -1.0]:
        prices.append(prices[-1] + step)

    index = pd.date_range("2026-01-01", periods=len(prices), freq="h", tz="UTC")
    close = pd.Series(prices, index=index)
    open_ = close.shift().fillna(close.iloc[0] - 0.2)
    high = pd.concat([open_, close], axis=1).max(axis=1) + 0.5
    low = pd.concat([open_, close], axis=1).min(axis=1) - 0.5
    volume = pd.Series(1000, index=index, dtype=float)

    first_peak = 87
    second_peak = 116
    high.iloc[first_peak] = close.iloc[first_peak] + 1.5
    high.iloc[second_peak] = close.iloc[second_peak] + 3.0
    open_.iloc[second_peak] = close.iloc[second_peak] + 0.8
    low.iloc[second_peak] = close.iloc[second_peak] - 1
    volume.iloc[second_peak] = 4000

    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        },
        index=index,
    )


def _top_strategy(**overrides: object) -> RsiBearishDivergenceStrategy:
    params: dict[str, object] = {
        "ema_fast": 10,
        "ema_mid": 20,
        "ema_slow": 40,
        "lookback": 80,
        "pivot_left": 3,
        "pivot_right": 3,
        "wave_peak_window": 3,
        "wave_confirm_bars": 3,
        "min_wave_tops": 2,
        "min_pivot_distance": 8,
        "max_pivot_distance": 60,
        "min_first_peak_rsi": 55,
        "min_rsi_drop": 1,
        "peak_volume_multiplier": 1.5,
        "target_reward_r": 3,
    }
    params.update(overrides)
    return RsiBearishDivergenceStrategy(**params)


def test_registry_builds_all_strategies() -> None:
    context = StrategyContext(symbol="BTCUSDT", timeframe="1h", frame=_frame())

    for name in list_strategies():
        strategy = build_strategy(name)
        signals = strategy.evaluate(context)
        assert isinstance(signals, list)


def test_bearish_divergence_plans_limit_short_on_stage_top() -> None:
    frame = _top_model_frame()
    strategy = _top_strategy()

    signals = strategy.evaluate(StrategyContext(symbol="BTCUSDT", timeframe="1h", frame=frame.iloc[:120]))

    assert len(signals) == 1
    assert signals[0].side == SignalSide.SHORT
    assert signals[0].metadata["top_phase"] == "limit_short_plan"
    assert signals[0].metadata["current_peak_high"] > signals[0].metadata["previous_peak_high"]
    assert signals[0].metadata["current_peak_rsi"] < signals[0].metadata["previous_peak_rsi"]
    assert signals[0].metadata["entry_limit"] > signals[0].price
    assert signals[0].metadata["reward_r_1"] == 3


def test_bearish_divergence_does_not_repeat_same_peak() -> None:
    frame = _top_model_frame()
    strategy = _top_strategy()

    first = strategy.evaluate(StrategyContext(symbol="BTCUSDT", timeframe="1h", frame=frame.iloc[:120]))
    second = strategy.evaluate(StrategyContext(symbol="BTCUSDT", timeframe="1h", frame=frame.iloc[:121]))

    assert len(first) == 1
    assert second == []


def test_bearish_divergence_requires_volume_stall_for_high_score() -> None:
    frame = _top_model_frame()
    frame["volume"] = 1000
    strategy = _top_strategy()

    signals = strategy.evaluate(StrategyContext(symbol="BTCUSDT", timeframe="1h", frame=frame.iloc[:120]))

    assert signals == []


def test_macd_kdj_resonance_emits_long_signal(monkeypatch: MonkeyPatch) -> None:
    frame = _frame(90)
    index = frame.index
    macd_frame = pd.DataFrame(
        {
            "macd_dif": [0.1] * 88 + [0.1, 0.3],
            "macd_dea": [0.2] * 90,
            "macd_hist": [-0.1] * 89 + [0.1],
        },
        index=index,
    )
    kdj_frame = pd.DataFrame(
        {
            "kdj_k": [30.0] * 88 + [10.0, 18.0],
            "kdj_d": [30.0] * 88 + [15.0, 14.0],
            "kdj_j": [30.0] * 89 + [10.0],
        },
        index=index,
    )
    monkeypatch.setattr("cybertrade.strategies.macd_kdj.macd", lambda *args, **kwargs: macd_frame)
    monkeypatch.setattr("cybertrade.strategies.macd_kdj.kdj", lambda *args, **kwargs: kdj_frame)

    strategy = MacdKdjResonanceStrategy(min_bars=80)
    signals = strategy.evaluate(StrategyContext(symbol="BTCUSDT", timeframe="1h", frame=frame))

    assert len(signals) == 1
    assert signals[0].side == SignalSide.LONG
    assert signals[0].metadata["stop_loss"] < signals[0].price
    assert signals[0].metadata["take_profit_1"] > signals[0].price


def test_macd_kdj_resonance_emits_short_signal(monkeypatch: MonkeyPatch) -> None:
    frame = _frame(90)
    index = frame.index
    macd_frame = pd.DataFrame(
        {
            "macd_dif": [-0.2] * 88 + [-0.1, -0.3],
            "macd_dea": [-0.2] * 90,
            "macd_hist": [0.1] * 89 + [-0.1],
        },
        index=index,
    )
    kdj_frame = pd.DataFrame(
        {
            "kdj_k": [70.0] * 88 + [90.0, 82.0],
            "kdj_d": [70.0] * 88 + [85.0, 86.0],
            "kdj_j": [70.0] * 89 + [90.0],
        },
        index=index,
    )
    monkeypatch.setattr("cybertrade.strategies.macd_kdj.macd", lambda *args, **kwargs: macd_frame)
    monkeypatch.setattr("cybertrade.strategies.macd_kdj.kdj", lambda *args, **kwargs: kdj_frame)

    strategy = MacdKdjResonanceStrategy(min_bars=80)
    signals = strategy.evaluate(StrategyContext(symbol="BTCUSDT", timeframe="1h", frame=frame))

    assert len(signals) == 1
    assert signals[0].side == SignalSide.SHORT
    assert signals[0].metadata["stop_loss"] > signals[0].price
    assert signals[0].metadata["take_profit_1"] < signals[0].price
