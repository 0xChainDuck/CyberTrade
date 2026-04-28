from __future__ import annotations

from pathlib import Path

import pandas as pd

from cybertrade.data.base import MarketDataProvider


class CsvMarketDataProvider(MarketDataProvider):
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    async def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 300) -> pd.DataFrame:
        frame = pd.read_csv(self.path)
        timestamp_column = "timestamp" if "timestamp" in frame.columns else frame.columns[0]
        frame[timestamp_column] = pd.to_datetime(frame[timestamp_column], utc=True)
        frame = frame.set_index(timestamp_column).sort_index()
        required = {"open", "high", "low", "close", "volume"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"CSV is missing columns: {', '.join(sorted(missing))}")
        return frame.tail(limit)
