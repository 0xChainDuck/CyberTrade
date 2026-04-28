from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from cybertrade.data.binance import _drop_unclosed_bars, _timeframe_delta


@pytest.mark.parametrize(
    ("timeframe", "expected"),
    [
        ("15m", timedelta(minutes=15)),
        ("1h", timedelta(hours=1)),
        ("4h", timedelta(hours=4)),
        ("1d", timedelta(days=1)),
    ],
)
def test_timeframe_delta(timeframe: str, expected: timedelta) -> None:
    assert _timeframe_delta(timeframe) == expected


def test_drop_unclosed_bars() -> None:
    index = pd.date_range("2026-01-01", periods=2, freq="h", tz="UTC")
    frame = pd.DataFrame(
        {
            "open": [1, 2],
            "high": [2, 3],
            "low": [0.5, 1.5],
            "close": [1.5, 2.5],
            "volume": [100, 200],
            "close_time": [
                pd.Timestamp("2026-01-01 00:59:59", tz="UTC"),
                pd.Timestamp("2026-01-01 01:59:59", tz="UTC"),
            ],
        },
        index=index,
    )

    result = _drop_unclosed_bars(frame, now=datetime(2026, 1, 1, 1, 30, tzinfo=UTC))

    assert len(result) == 1
    assert result.index[0] == index[0]
