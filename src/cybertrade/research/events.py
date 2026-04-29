from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from cybertrade.indicators import rolling_zscore


@dataclass(frozen=True)
class EventDefinition:
    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EventOccurrence:
    event: str
    timestamp: pd.Timestamp
    index: int
    price: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EventForwardReturn:
    event: EventOccurrence
    horizon: int
    return_pct: float
    max_up_pct: float
    max_down_pct: float


@dataclass(frozen=True)
class EventStudySummary:
    event: str
    horizon: int
    samples: int
    win_rate: float
    mean_return: float
    median_return: float
    mean_max_up: float
    mean_max_down: float
    payoff_ratio: float


def list_event_definitions() -> list[EventDefinition]:
    return [
        EventDefinition(
            name="volume_spike",
            description="Volume is statistically abnormal versus its rolling history.",
            parameters={"window": 50, "min_zscore": 3.0},
        ),
        EventDefinition(
            name="failed_breakout",
            description="High breaks a lookback high but close falls back below it.",
            parameters={"lookback": 50, "min_break_pct": 0.002},
        ),
        EventDefinition(
            name="wick_rejection",
            description="A long lower or upper wick rejects an intrabar extreme.",
            parameters={"min_wick_ratio": 0.55, "min_range_pct": 0.01},
        ),
        EventDefinition(
            name="volume_stall",
            description="Volume spikes but the candle body stays small relative to range.",
            parameters={"window": 50, "min_zscore": 2.5, "max_body_ratio": 0.25},
        ),
    ]


def detect_events(frame: pd.DataFrame, event_name: str, **params: Any) -> list[EventOccurrence]:
    frame = _validate_frame(frame)
    if event_name == "volume_spike":
        return detect_volume_spikes(frame, **params)
    if event_name == "failed_breakout":
        return detect_failed_breakouts(frame, **params)
    if event_name == "wick_rejection":
        return detect_wick_rejections(frame, **params)
    if event_name == "volume_stall":
        return detect_volume_stalls(frame, **params)
    supported = ", ".join(definition.name for definition in list_event_definitions())
    raise ValueError(f"Unknown event '{event_name}'. Supported events: {supported}")


def detect_volume_spikes(
    frame: pd.DataFrame,
    *,
    window: int = 50,
    min_zscore: float = 3.0,
) -> list[EventOccurrence]:
    volume_z = rolling_zscore(frame["volume"], window=window)
    events: list[EventOccurrence] = []
    for index, zscore in enumerate(volume_z):
        if pd.isna(zscore) or float(zscore) < min_zscore:
            continue
        events.append(
            _event(
                frame,
                index,
                "volume_spike",
                {"volume_zscore": float(zscore), "window": window},
            )
        )
    return events


def detect_failed_breakouts(
    frame: pd.DataFrame,
    *,
    lookback: int = 50,
    min_break_pct: float = 0.002,
) -> list[EventOccurrence]:
    prior_high = frame["high"].shift(1).rolling(window=lookback, min_periods=lookback).max()
    events: list[EventOccurrence] = []
    for index in range(len(frame)):
        level = prior_high.iloc[index]
        if pd.isna(level) or level <= 0:
            continue
        high = float(frame["high"].iloc[index])
        close = float(frame["close"].iloc[index])
        break_pct = (high - float(level)) / float(level)
        if high > float(level) and close < float(level) and break_pct >= min_break_pct:
            events.append(
                _event(
                    frame,
                    index,
                    "failed_breakout",
                    {
                        "breakout_level": float(level),
                        "break_pct": break_pct,
                        "lookback": lookback,
                    },
                )
            )
    return events


def detect_wick_rejections(
    frame: pd.DataFrame,
    *,
    min_wick_ratio: float = 0.55,
    min_range_pct: float = 0.01,
) -> list[EventOccurrence]:
    events: list[EventOccurrence] = []
    for index, row in enumerate(frame.itertuples()):
        high = float(row.high)
        low = float(row.low)
        open_ = float(row.open)
        close = float(row.close)
        price_range = high - low
        if price_range <= 0 or price_range / close < min_range_pct:
            continue
        upper_wick = high - max(open_, close)
        lower_wick = min(open_, close) - low
        upper_ratio = upper_wick / price_range
        lower_ratio = lower_wick / price_range
        if upper_ratio >= min_wick_ratio:
            events.append(
                _event(
                    frame,
                    index,
                    "wick_rejection",
                    {"side": "upper", "wick_ratio": upper_ratio, "range_pct": price_range / close},
                )
            )
        if lower_ratio >= min_wick_ratio:
            events.append(
                _event(
                    frame,
                    index,
                    "wick_rejection",
                    {"side": "lower", "wick_ratio": lower_ratio, "range_pct": price_range / close},
                )
            )
    return events


def detect_volume_stalls(
    frame: pd.DataFrame,
    *,
    window: int = 50,
    min_zscore: float = 2.5,
    max_body_ratio: float = 0.25,
) -> list[EventOccurrence]:
    volume_z = rolling_zscore(frame["volume"], window=window)
    events: list[EventOccurrence] = []
    for index, row in enumerate(frame.itertuples()):
        zscore = volume_z.iloc[index]
        if pd.isna(zscore) or float(zscore) < min_zscore:
            continue
        price_range = float(row.high) - float(row.low)
        if price_range <= 0:
            continue
        body_ratio = abs(float(row.close) - float(row.open)) / price_range
        if body_ratio <= max_body_ratio:
            events.append(
                _event(
                    frame,
                    index,
                    "volume_stall",
                    {"volume_zscore": float(zscore), "body_ratio": body_ratio, "window": window},
                )
            )
    return events


def forward_returns(
    frame: pd.DataFrame,
    events: list[EventOccurrence],
    horizons: list[int],
) -> list[EventForwardReturn]:
    frame = _validate_frame(frame)
    results: list[EventForwardReturn] = []
    for event in events:
        entry_price = event.price
        if entry_price <= 0:
            continue
        for horizon in horizons:
            end_index = event.index + horizon
            if horizon <= 0 or end_index >= len(frame):
                continue
            future = frame.iloc[event.index + 1 : end_index + 1]
            exit_price = float(frame["close"].iloc[end_index])
            results.append(
                EventForwardReturn(
                    event=event,
                    horizon=horizon,
                    return_pct=(exit_price - entry_price) / entry_price,
                    max_up_pct=(float(future["high"].max()) - entry_price) / entry_price,
                    max_down_pct=(float(future["low"].min()) - entry_price) / entry_price,
                )
            )
    return results


def summarize_forward_returns(results: list[EventForwardReturn]) -> list[EventStudySummary]:
    if not results:
        return []
    rows = [
        {
            "event": result.event.event,
            "horizon": result.horizon,
            "return_pct": result.return_pct,
            "max_up_pct": result.max_up_pct,
            "max_down_pct": result.max_down_pct,
        }
        for result in results
    ]
    frame = pd.DataFrame(rows)
    summaries: list[EventStudySummary] = []
    for (event, horizon), group in frame.groupby(["event", "horizon"], sort=True):
        wins = group.loc[group["return_pct"] > 0, "return_pct"]
        losses = group.loc[group["return_pct"] < 0, "return_pct"]
        avg_win = float(wins.mean()) if not wins.empty else 0.0
        avg_loss = abs(float(losses.mean())) if not losses.empty else 0.0
        summaries.append(
            EventStudySummary(
                event=str(event),
                horizon=int(horizon),
                samples=int(len(group)),
                win_rate=float((group["return_pct"] > 0).mean()),
                mean_return=float(group["return_pct"].mean()),
                median_return=float(group["return_pct"].median()),
                mean_max_up=float(group["max_up_pct"].mean()),
                mean_max_down=float(group["max_down_pct"].mean()),
                payoff_ratio=avg_win / avg_loss if avg_loss else 0.0,
            )
        )
    return summaries


def run_event_study(
    frame: pd.DataFrame,
    event_name: str,
    horizons: list[int],
    **params: Any,
) -> tuple[list[EventOccurrence], list[EventStudySummary]]:
    events = detect_events(frame, event_name, **params)
    returns = forward_returns(frame, events, horizons)
    return events, summarize_forward_returns(returns)


def _event(
    frame: pd.DataFrame,
    index: int,
    name: str,
    metadata: dict[str, Any],
) -> EventOccurrence:
    return EventOccurrence(
        event=name,
        timestamp=pd.Timestamp(frame.index[index]),
        index=index,
        price=float(frame["close"].iloc[index]),
        metadata=metadata,
    )


def _validate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Frame is missing columns: {', '.join(sorted(missing))}")
    return frame.sort_index()
