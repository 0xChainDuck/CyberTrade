from __future__ import annotations

import pandas as pd

from cybertrade.indicators import moving_average, rsi


def test_moving_average() -> None:
    series = pd.Series([1, 2, 3, 4, 5])

    result = moving_average(series, 3)

    assert result.iloc[-1] == 4


def test_rsi_bounds() -> None:
    series = pd.Series([1, 2, 3, 2, 4, 5, 4, 6, 7, 8, 9, 8, 10, 11, 12, 13, 14])

    result = rsi(series, 14).dropna()

    assert not result.empty
    assert result.between(0, 100).all()
