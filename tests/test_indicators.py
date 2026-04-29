from __future__ import annotations

import pandas as pd

from cybertrade.indicators import kdj, moving_average, rsi


def test_moving_average() -> None:
    series = pd.Series([1, 2, 3, 4, 5])

    result = moving_average(series, 3)

    assert result.iloc[-1] == 4


def test_rsi_bounds() -> None:
    series = pd.Series([1, 2, 3, 2, 4, 5, 4, 6, 7, 8, 9, 8, 10, 11, 12, 13, 14])

    result = rsi(series, 14).dropna()

    assert not result.empty
    assert result.between(0, 100).all()


def test_kdj_returns_k_d_j_columns() -> None:
    index = pd.date_range("2026-01-01", periods=30, freq="h", tz="UTC")
    close = pd.Series(range(100, 130), dtype=float, index=index)
    frame = pd.DataFrame(
        {
            "open": close - 0.2,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": 1000,
        },
        index=index,
    )

    result = kdj(frame).dropna()

    assert list(result.columns) == ["kdj_k", "kdj_d", "kdj_j"]
    assert not result.empty
