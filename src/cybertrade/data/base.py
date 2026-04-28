from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

import pandas as pd


class MarketDataProvider(ABC):
    @abstractmethod
    async def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 300) -> pd.DataFrame:
        """Fetch OHLCV bars indexed by timestamp."""

    async def fetch_ohlcv_range(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime,
    ) -> pd.DataFrame:
        frame = await self.fetch_ohlcv(symbol, timeframe, limit=1_000_000)
        return frame.loc[(frame.index >= pd.Timestamp(start)) & (frame.index <= pd.Timestamp(end))]

    async def fetch_symbols(self, quote_asset: str = "USDT") -> list[str]:
        raise NotImplementedError
