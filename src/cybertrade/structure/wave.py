from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class WavePoint:
    kind: str
    index: int
    timestamp: pd.Timestamp
    price: float
    close: float
    rsi: float
    dif: float
    volume: float


@dataclass(frozen=True)
class WaveStructure:
    points: list[WavePoint]
    highs: list[WavePoint]
    lows: list[WavePoint]
    is_uptrend: bool

    @property
    def latest_high(self) -> WavePoint | None:
        return self.highs[-1] if self.highs else None

    @property
    def previous_high(self) -> WavePoint | None:
        return self.highs[-2] if len(self.highs) >= 2 else None


def parse_wave_structure(
    frame: pd.DataFrame,
    *,
    atr_column: str = "atr",
    rsi_column: str = "rsi",
    dif_column: str = "macd_dif",
    reversal_atr: float = 1.6,
    min_leg_bars: int = 3,
    min_uptrend_highs: int = 3,
) -> WaveStructure:
    """Parse significant price waves using ATR reversals.

    A wave top is confirmed only after price pulls back by `reversal_atr * ATR`.
    This intentionally lags a little, but it filters noisy local highs and gives the
    strategy a stable market-structure layer to reason about.
    """
    if frame.empty:
        return WaveStructure(points=[], highs=[], lows=[], is_uptrend=False)

    points: list[WavePoint] = []
    valid_start = _first_valid_index(frame, [atr_column, rsi_column, dif_column])
    if valid_start is None:
        return WaveStructure(points=[], highs=[], lows=[], is_uptrend=False)

    direction = 0
    candidate_high = valid_start
    candidate_low = valid_start
    last_confirmed_index = valid_start

    for index in range(valid_start + 1, len(frame)):
        atr_value = frame[atr_column].iloc[index]
        if pd.isna(atr_value) or float(atr_value) <= 0:
            continue
        threshold = float(atr_value) * reversal_atr

        if frame["high"].iloc[index] >= frame["high"].iloc[candidate_high]:
            candidate_high = index
        if frame["low"].iloc[index] <= frame["low"].iloc[candidate_low]:
            candidate_low = index

        if direction >= 0:
            pullback = float(frame["high"].iloc[candidate_high] - frame["low"].iloc[index])
            enough_bars = index - candidate_high >= min_leg_bars
            if candidate_high > last_confirmed_index and enough_bars and pullback >= threshold:
                points.append(_point(frame, candidate_high, "high", rsi_column, dif_column))
                direction = -1
                last_confirmed_index = candidate_high
                candidate_low = index
                candidate_high = index
                continue

        if direction <= 0:
            rebound = float(frame["high"].iloc[index] - frame["low"].iloc[candidate_low])
            enough_bars = index - candidate_low >= min_leg_bars
            if candidate_low > last_confirmed_index and enough_bars and rebound >= threshold:
                points.append(_point(frame, candidate_low, "low", rsi_column, dif_column))
                direction = 1
                last_confirmed_index = candidate_low
                candidate_high = index
                candidate_low = index

    points = _dedupe_adjacent(points)
    highs = [point for point in points if point.kind == "high"]
    lows = [point for point in points if point.kind == "low"]
    return WaveStructure(
        points=points,
        highs=highs,
        lows=lows,
        is_uptrend=_is_uptrend(highs, lows, min_uptrend_highs),
    )


def _first_valid_index(frame: pd.DataFrame, columns: list[str]) -> int | None:
    for index in range(len(frame)):
        if all(column in frame and not pd.isna(frame[column].iloc[index]) for column in columns):
            return index
    return None


def _point(
    frame: pd.DataFrame,
    index: int,
    kind: str,
    rsi_column: str,
    dif_column: str,
) -> WavePoint:
    price_column = "high" if kind == "high" else "low"
    return WavePoint(
        kind=kind,
        index=index,
        timestamp=pd.Timestamp(frame.index[index]),
        price=float(frame[price_column].iloc[index]),
        close=float(frame["close"].iloc[index]),
        rsi=float(frame[rsi_column].iloc[index]),
        dif=float(frame[dif_column].iloc[index]),
        volume=float(frame["volume"].iloc[index]),
    )


def _dedupe_adjacent(points: list[WavePoint]) -> list[WavePoint]:
    deduped: list[WavePoint] = []
    for point in points:
        if not deduped or deduped[-1].kind != point.kind:
            deduped.append(point)
            continue
        previous = deduped[-1]
        if point.kind == "high" and point.price > previous.price:
            deduped[-1] = point
        elif point.kind == "low" and point.price < previous.price:
            deduped[-1] = point
    return deduped


def _is_uptrend(highs: list[WavePoint], lows: list[WavePoint], min_highs: int) -> bool:
    if len(highs) < min_highs:
        return False
    recent_highs = highs[-min_highs:]
    higher_highs = all(
        current.close > previous.close
        for previous, current in zip(recent_highs, recent_highs[1:], strict=False)
    )
    if len(lows) < 2:
        return higher_highs
    recent_lows = lows[-min(len(lows), min_highs) :]
    higher_lows = all(
        current.price >= previous.price
        for previous, current in zip(recent_lows, recent_lows[1:], strict=False)
    )
    return higher_highs and higher_lows
