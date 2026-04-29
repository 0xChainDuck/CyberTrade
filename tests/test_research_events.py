from __future__ import annotations

import pandas as pd

from cybertrade.research import detect_events, run_event_study


def _frame() -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=80, freq="h", tz="UTC")
    close = pd.Series(100.0, index=index)
    high = close + 1
    low = close - 1
    open_ = close.copy()
    volume = pd.Series(100.0, index=index)

    volume.iloc[60] = 1000.0
    open_.iloc[60] = 100.0
    close.iloc[60] = 100.5
    high.iloc[60] = 103.0
    low.iloc[60] = 99.5

    close.iloc[61:65] = [101.0, 102.0, 103.0, 104.0]
    high.iloc[61:65] = [101.5, 102.5, 103.5, 104.5]
    low.iloc[61:65] = [100.5, 101.5, 102.5, 103.5]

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


def test_detect_volume_spike() -> None:
    events = detect_events(_frame(), "volume_spike", window=20, min_zscore=3)

    assert len(events) == 1
    assert events[0].timestamp == pd.Timestamp("2026-01-03 12:00", tz="UTC")
    assert events[0].metadata["volume_zscore"] >= 3


def test_event_study_summarizes_forward_returns() -> None:
    events, summaries = run_event_study(_frame(), "volume_spike", [4], window=20, min_zscore=3)

    assert len(events) == 1
    assert len(summaries) == 1
    assert summaries[0].horizon == 4
    assert summaries[0].samples == 1
    assert summaries[0].mean_return > 0


def test_failed_breakout_detection() -> None:
    frame = _frame()
    frame.iloc[70, frame.columns.get_loc("high")] = 106.0
    frame.iloc[70, frame.columns.get_loc("close")] = 104.0

    events = detect_events(frame, "failed_breakout", lookback=20, min_break_pct=0.001)

    assert any(event.metadata["breakout_level"] == 104.5 for event in events)
