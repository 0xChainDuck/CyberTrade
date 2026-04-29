from __future__ import annotations

from cybertrade.strategies.base import Strategy
from cybertrade.strategies.divergence import (
    RsiBearishDivergenceStrategy,
    RsiBullishAccumulationStrategy,
)
from cybertrade.strategies.macd_kdj import MacdKdjResonanceStrategy
from cybertrade.strategies.oi import OiAnomalyStrategy
from cybertrade.strategies.trend import MaPullbackLongStrategy

STRATEGIES: dict[str, type[Strategy]] = {
    "rsi_bearish_divergence": RsiBearishDivergenceStrategy,
    "rsi_bullish_accumulation": RsiBullishAccumulationStrategy,
    "ma_pullback_long": MaPullbackLongStrategy,
    "macd_kdj_resonance": MacdKdjResonanceStrategy,
    "oi_anomaly": OiAnomalyStrategy,
}


def build_strategy(name: str, **parameters: object) -> Strategy:
    try:
        strategy_type = STRATEGIES[name]
    except KeyError as exc:
        available = ", ".join(sorted(STRATEGIES))
        raise ValueError(f"Unknown strategy '{name}'. Available: {available}") from exc
    return strategy_type(**parameters)


def list_strategies() -> list[str]:
    return sorted(STRATEGIES)
