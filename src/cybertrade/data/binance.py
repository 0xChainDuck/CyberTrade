from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pandas as pd

from cybertrade.config import Settings, get_settings
from cybertrade.data.base import MarketDataProvider


class BinanceFuturesProvider(MarketDataProvider):
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    async def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 300) -> pd.DataFrame:
        async with httpx.AsyncClient(base_url=str(self.settings.binance_base_url), timeout=15) as client:
            response = await client.get(
                "/fapi/v1/klines",
                params={"symbol": symbol.upper(), "interval": timeframe, "limit": limit},
            )
            response.raise_for_status()
        rows: list[list[Any]] = response.json()
        return _drop_unclosed_bars(_klines_to_frame(rows))

    async def fetch_ohlcv_range(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime,
    ) -> pd.DataFrame:
        start_time = _to_utc(start)
        end_time = _to_utc(end)
        if end_time <= start_time:
            raise ValueError("end must be later than start")

        frames: list[pd.DataFrame] = []
        current = start_time
        async with httpx.AsyncClient(base_url=str(self.settings.binance_base_url), timeout=20) as client:
            while current < end_time:
                response = await client.get(
                    "/fapi/v1/klines",
                    params={
                        "symbol": symbol.upper(),
                        "interval": timeframe,
                        "limit": 1500,
                        "startTime": int(current.timestamp() * 1000),
                        "endTime": int(end_time.timestamp() * 1000),
                    },
                )
                response.raise_for_status()
                rows: list[list[Any]] = response.json()
                if not rows:
                    break
                frame = _klines_to_frame(rows)
                frames.append(frame)
                last_open_time = frame.index[-1].to_pydatetime()
                next_time = last_open_time + _timeframe_delta(timeframe)
                if next_time <= current:
                    break
                current = next_time

        if not frames:
            return pd.DataFrame(
                columns=[
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "quote_volume",
                    "trades",
                    "taker_buy_base",
                    "taker_buy_quote",
                ]
            )

        result = pd.concat(frames).sort_index()
        result = result[~result.index.duplicated(keep="first")]
        return result.loc[(result.index >= pd.Timestamp(start_time)) & (result.index <= pd.Timestamp(end_time))]

    async def fetch_symbols(self, quote_asset: str = "USDT") -> list[str]:
        async with httpx.AsyncClient(base_url=str(self.settings.binance_base_url), timeout=15) as client:
            response = await client.get("/fapi/v1/exchangeInfo")
            response.raise_for_status()
        payload = response.json()
        symbols = []
        for item in payload["symbols"]:
            if (
                item.get("contractType") == "PERPETUAL"
                and item.get("quoteAsset") == quote_asset
                and item.get("status") == "TRADING"
            ):
                symbols.append(item["symbol"])
        return sorted(symbols)


def _klines_to_frame(rows: list[list[Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(
        rows,
        columns=[
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_volume",
            "trades",
            "taker_buy_base",
            "taker_buy_quote",
            "ignore",
        ],
    )
    numeric_columns = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "trades",
        "taker_buy_base",
        "taker_buy_quote",
    ]
    frame[numeric_columns] = frame[numeric_columns].astype(float)
    frame["timestamp"] = pd.to_datetime(frame["open_time"], unit="ms", utc=True)
    frame["close_time"] = pd.to_datetime(frame["close_time"], unit="ms", utc=True)
    return frame.set_index("timestamp")[
        [
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_volume",
            "trades",
            "taker_buy_base",
            "taker_buy_quote",
            "close_time",
        ]
    ]


def _drop_unclosed_bars(frame: pd.DataFrame, now: datetime | None = None) -> pd.DataFrame:
    if frame.empty or "close_time" not in frame.columns:
        return frame
    current_time = pd.Timestamp(now or datetime.now(UTC))
    return frame.loc[frame["close_time"] <= current_time].copy()


def _to_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _timeframe_delta(timeframe: str) -> timedelta:
    unit = timeframe[-1]
    amount = int(timeframe[:-1])
    if unit == "m":
        return timedelta(minutes=amount)
    if unit == "h":
        return timedelta(hours=amount)
    if unit == "d":
        return timedelta(days=amount)
    if unit == "w":
        return timedelta(weeks=amount)
    raise ValueError(f"Unsupported timeframe: {timeframe}")
