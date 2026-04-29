from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from cybertrade.indicators import adx, atr, ema, macd, moving_average, rsi
from cybertrade.strategies.base import Strategy
from cybertrade.structure import WavePoint, WaveStructure, parse_wave_structure
from cybertrade.types import Signal, SignalSide, StrategyContext


@dataclass(frozen=True)
class Peak:
    start: int
    end: int
    price_index: int
    price_high: float
    price_bar_rsi: float
    price_bar_volume: float
    rsi_high: float
    volume_high: float
    close_high: float = 0.0
    close_high_index: int = 0
    close_high_rsi: float = 0.0


@dataclass(frozen=True)
class DivergenceSetup:
    kind: str
    confidence: float
    reason: str
    near_prior_close_high: bool
    price_higher_high: bool
    rsi_lag: bool
    volume_dry: bool
    volume_expands: bool


@dataclass(frozen=True)
class PendingTop:
    setup: DivergenceSetup
    timestamp: pd.Timestamp
    peak_high: float
    signal_close: float
    failure_level: float
    confirmation_level: float
    expires_at_index: int
    metadata: dict[str, object]


@dataclass(frozen=True)
class TradePlan:
    entry_aggressive: float
    entry_limit: float
    stop_loss: float
    take_profit_1: float
    take_profit_2: float
    take_profit_3: float
    risk_per_unit: float
    reward_r_1: float
    reward_r_2: float
    reward_r_3: float
    stop_capped: bool


@dataclass(frozen=True)
class TopModel:
    phase: str
    score: int
    confidence: float
    ph1: Peak
    ph2: Peak
    break_level: float
    retest_high: float
    retest_low: float
    break_index: int
    retest_index: int
    rsi_drop: float
    macd_weak: bool
    volume_climax: bool
    weak_close: bool
    breakdown: bool
    failed_retest: bool
    retest_volume_shrink: bool
    high_zone: bool
    uptrend: bool


def _latest_two_swings(series: pd.Series, kind: str, lookback: int) -> list[int]:
    window = series.tail(lookback)
    indexes: list[int] = []
    values = window.reset_index(drop=True)
    for pos in range(1, len(values) - 1):
        left, value, right = values.iloc[pos - 1], values.iloc[pos], values.iloc[pos + 1]
        if kind == "high" and value > left and value > right:
            indexes.append(len(series) - len(values) + pos)
        if kind == "low" and value < left and value < right:
            indexes.append(len(series) - len(values) + pos)
    return indexes[-2:]


def _find_price_peaks(frame: pd.DataFrame, peak_window: int, merge_bars: int) -> list[Peak]:
    local_highs: list[int] = []
    highs = frame["high"].reset_index(drop=True)
    for pos in range(peak_window, len(highs) - peak_window):
        center = highs.iloc[pos]
        left = highs.iloc[pos - peak_window : pos]
        right = highs.iloc[pos + 1 : pos + peak_window + 1]
        if center >= left.max() and center > right.max():
            local_highs.append(pos)

    groups: list[list[int]] = []
    for pos in local_highs:
        if groups and pos - groups[-1][-1] <= merge_bars:
            groups[-1].append(pos)
        else:
            groups.append([pos])

    peaks: list[Peak] = []
    for group in groups:
        start = max(0, group[0] - peak_window)
        end = min(len(frame) - 1, group[-1] + peak_window)
        region = frame.iloc[start : end + 1]
        price_label = region["high"].idxmax()
        price_index = frame.index.get_loc(price_label)
        peaks.append(_build_peak(frame, price_index, peak_window))
    return peaks


def _build_peak(frame: pd.DataFrame, price_index: int, peak_window: int) -> Peak:
    start = max(0, price_index - peak_window)
    end = min(len(frame) - 1, price_index + peak_window)
    region = frame.iloc[start : end + 1]
    close_label = region["close"].idxmax()
    close_high_index = frame.index.get_loc(close_label)
    return Peak(
        start=start,
        end=end,
        price_index=price_index,
        price_high=float(frame["high"].iloc[price_index]),
        price_bar_rsi=float(frame["rsi"].iloc[price_index]),
        price_bar_volume=float(frame["volume"].iloc[price_index]),
        rsi_high=float(region["rsi"].max()),
        volume_high=float(region["volume"].max()),
        close_high=float(region["close"].max()),
        close_high_index=close_high_index,
        close_high_rsi=float(frame["rsi"].iloc[close_high_index]),
    )


def _recent_new_high_candidate(
    frame: pd.DataFrame,
    peak_window: int,
    signal_age_bars: int,
    min_peak_distance: int,
) -> Peak | None:
    if len(frame) <= min_peak_distance + 1:
        return None
    recent = frame.tail(signal_age_bars + 1)
    price_label = recent["high"].idxmax()
    price_index = frame.index.get_loc(price_label)
    prior = frame.iloc[: max(0, price_index - min_peak_distance)]
    if prior.empty:
        return None
    if frame["high"].iloc[price_index] <= prior["high"].max():
        return None
    return _build_peak(frame, price_index, peak_window)


def _recent_close_retest_candidate(
    frame: pd.DataFrame,
    peak_window: int,
    signal_age_bars: int,
    min_peak_distance: int,
    close_retest_tolerance: float,
) -> Peak | None:
    if len(frame) <= min_peak_distance + 1:
        return None
    recent = frame.tail(signal_age_bars + 1)
    price_label = recent["high"].idxmax()
    price_index = frame.index.get_loc(price_label)
    prior = frame.iloc[: max(0, price_index - min_peak_distance)]
    if prior.empty:
        return None
    previous_close_high = float(prior["close"].max())
    if frame["high"].iloc[price_index] < previous_close_high * (1 - close_retest_tolerance):
        return None
    return _build_peak(frame, price_index, peak_window)


def _merge_recent_candidate(peaks: list[Peak], candidate: Peak | None) -> list[Peak]:
    if candidate is None:
        return peaks
    without_same_peak = [peak for peak in peaks if peak.price_index != candidate.price_index]
    return sorted([*without_same_peak, candidate], key=lambda peak: peak.price_index)


def _merge_nearby_peak_clusters(frame: pd.DataFrame, peaks: list[Peak], cluster_bars: int) -> list[Peak]:
    if cluster_bars <= 0 or not peaks:
        return peaks
    clusters: list[list[Peak]] = []
    for peak in sorted(peaks, key=lambda item: item.price_index):
        if clusters and peak.price_index - clusters[-1][-1].price_index <= cluster_bars:
            clusters[-1].append(peak)
        else:
            clusters.append([peak])

    merged: list[Peak] = []
    for cluster in clusters:
        if len(cluster) == 1:
            merged.append(cluster[0])
            continue
        start = min(peak.start for peak in cluster)
        end = max(peak.end for peak in cluster)
        region = frame.iloc[start : end + 1]
        high_label = region["high"].idxmax()
        close_label = region["close"].idxmax()
        high_index = frame.index.get_loc(high_label)
        close_high_index = frame.index.get_loc(close_label)
        merged.append(
            Peak(
                start=start,
                end=end,
                price_index=high_index,
                price_high=float(frame["high"].iloc[high_index]),
                price_bar_rsi=float(frame["rsi"].iloc[high_index]),
                price_bar_volume=float(frame["volume"].iloc[high_index]),
                rsi_high=float(region["rsi"].max()),
                volume_high=float(region["volume"].max()),
                close_high=float(region["close"].max()),
                close_high_index=close_high_index,
                close_high_rsi=float(frame["rsi"].iloc[close_high_index]),
            )
        )
    return merged


def _prior_momentum_reference(
    frame: pd.DataFrame,
    current_peak: Peak,
    reference_lookback: int,
) -> Peak | None:
    start = max(0, current_peak.price_index - reference_lookback)
    prior = frame.iloc[start : current_peak.price_index]
    if prior.empty:
        return None
    price_label = prior["high"].idxmax()
    price_index = frame.index.get_loc(price_label)
    close_label = prior["close"].idxmax()
    close_high_index = frame.index.get_loc(close_label)
    return Peak(
        start=start,
        end=current_peak.price_index - 1,
        price_index=price_index,
        price_high=float(prior["high"].max()),
        price_bar_rsi=float(frame["rsi"].iloc[price_index]),
        price_bar_volume=float(frame["volume"].iloc[price_index]),
        rsi_high=float(prior["rsi"].max()),
        volume_high=float(prior["volume"].max()),
        close_high=float(prior["close"].max()),
        close_high_index=close_high_index,
        close_high_rsi=float(frame["rsi"].iloc[close_high_index]),
    )


def _is_uptrend(frame: pd.DataFrame, ma_window: int, slope_bars: int) -> bool:
    if len(frame) < ma_window + slope_bars:
        return False
    ma = moving_average(frame["close"], ma_window)
    latest_ma = ma.iloc[-1]
    previous_ma = ma.iloc[-slope_bars]
    if pd.isna(latest_ma) or pd.isna(previous_ma):
        return False
    return bool(frame["close"].iloc[-1] > latest_ma and latest_ma > previous_ma)


def _build_trade_plan(
    *,
    frame: pd.DataFrame,
    entry_price: float,
    zone_high: float,
    zone_low: float,
    failure_level: float,
    buffer_pct: float,
    max_stop_pct: float,
    tp1_r: float,
    tp2_r: float,
    tp3_r: float,
) -> TradePlan | None:
    structure_stop = max(zone_high * (1 + buffer_pct), entry_price * (1 + buffer_pct))
    capped_stop = entry_price * (1 + max_stop_pct)
    stop_loss = min(structure_stop, capped_stop)
    risk = stop_loss - entry_price
    if risk <= 0:
        return None

    entry_limit = min(failure_level, entry_price + risk * 0.35)
    recent = frame.tail(min(len(frame), 24))
    broader = frame.tail(min(len(frame), 72))
    recent_low = float(recent["low"].min())
    broader_low = float(broader["low"].min())
    floor = entry_price * 0.35
    take_profit_1 = max(entry_price - risk * tp1_r, recent_low, floor)
    take_profit_2 = max(entry_price - risk * tp2_r, broader_low, floor)
    take_profit_3 = max(entry_price - risk * tp3_r, broader_low * 0.9, floor)

    return TradePlan(
        entry_aggressive=entry_price,
        entry_limit=entry_limit,
        stop_loss=stop_loss,
        take_profit_1=take_profit_1,
        take_profit_2=take_profit_2,
        take_profit_3=take_profit_3,
        risk_per_unit=risk,
        reward_r_1=(entry_price - take_profit_1) / risk,
        reward_r_2=(entry_price - take_profit_2) / risk,
        reward_r_3=(entry_price - take_profit_3) / risk,
        stop_capped=structure_stop > capped_stop,
    )


def _trade_plan_metadata(plan: TradePlan) -> dict[str, float]:
    return {
        "entry_aggressive": plan.entry_aggressive,
        "entry_limit": plan.entry_limit,
        "stop_loss": plan.stop_loss,
        "take_profit_1": plan.take_profit_1,
        "take_profit_2": plan.take_profit_2,
        "take_profit_3": plan.take_profit_3,
        "risk_per_unit": plan.risk_per_unit,
        "reward_r_1": plan.reward_r_1,
        "reward_r_2": plan.reward_r_2,
        "reward_r_3": plan.reward_r_3,
        "stop_capped": plan.stop_capped,
    }


def _classify_bearish_divergence(
    *,
    price_higher_high: bool,
    near_prior_close_high: bool,
    rsi_drop: float,
    min_rsi_drop: float,
    rsi_lag_drop: float,
    volume_ratio: float,
    max_volume_ratio: float,
    volume_expansion_ratio: float,
    new_high_pct: float,
) -> DivergenceSetup | None:
    rsi_strong_lag = rsi_drop >= min_rsi_drop
    rsi_lag = rsi_drop >= rsi_lag_drop
    volume_dry = volume_ratio <= max_volume_ratio
    volume_expands = volume_ratio >= volume_expansion_ratio

    if price_higher_high and rsi_strong_lag and volume_dry:
        confidence = min(0.9, 0.76 + min(rsi_drop, 20) / 200 + min(1 - volume_ratio, 0.8) / 10)
        return DivergenceSetup(
            kind="volume_dry_new_high",
            confidence=confidence,
            reason="New high with clear RSI lag and weaker volume",
            near_prior_close_high=near_prior_close_high,
            price_higher_high=price_higher_high,
            rsi_lag=True,
            volume_dry=True,
            volume_expands=False,
        )

    if price_higher_high and rsi_lag and volume_expands:
        confidence = min(0.82, 0.68 + min(rsi_drop, 15) / 180 + min(new_high_pct, 0.2) / 5)
        return DivergenceSetup(
            kind="volume_expansion_new_high_rsi_lag",
            confidence=confidence,
            reason="New high on expanded volume, but RSI failed to confirm",
            near_prior_close_high=near_prior_close_high,
            price_higher_high=price_higher_high,
            rsi_lag=True,
            volume_dry=False,
            volume_expands=True,
        )

    if near_prior_close_high and rsi_strong_lag and volume_dry:
        confidence = min(0.72, 0.58 + min(rsi_drop, 20) / 250 + min(1 - volume_ratio, 0.8) / 12)
        return DivergenceSetup(
            kind="near_close_high_volume_dry",
            confidence=confidence,
            reason="Retest near prior closing high with clear RSI lag and weak volume",
            near_prior_close_high=near_prior_close_high,
            price_higher_high=price_higher_high,
            rsi_lag=True,
            volume_dry=True,
            volume_expands=False,
        )

    return None


class LegacyRsiBearishDivergenceStrategy(Strategy):
    def __init__(self, **parameters: object) -> None:
        super().__init__(name="rsi_bearish_divergence", parameters=parameters)
        self._last_signal_time: dict[tuple[str, str, str], pd.Timestamp] = {}
        self._pending_tops: dict[tuple[str, str, str], PendingTop] = {}

    def evaluate(self, context: StrategyContext) -> list[Signal]:
        frame = context.frame.copy()
        lookback = int(self.parameters.get("lookback", 120))
        min_rsi = float(self.parameters.get("min_rsi", 55))
        peak_window = int(self.parameters.get("peak_window", 2))
        peak_merge_bars = int(self.parameters.get("peak_merge_bars", 4))
        signal_age_bars = int(self.parameters.get("signal_age_bars", 0))
        min_peak_distance = int(self.parameters.get("min_peak_distance", 1))
        reference_lookback = int(self.parameters.get("reference_lookback", 48))
        min_new_high_pct = float(self.parameters.get("min_new_high_pct", 0.02))
        min_rsi_drop = float(self.parameters.get("min_rsi_drop", 7))
        rsi_lag_drop = float(self.parameters.get("rsi_lag_drop", 3))
        max_volume_ratio = float(self.parameters.get("max_volume_ratio", 0.8))
        volume_expansion_ratio = float(self.parameters.get("volume_expansion_ratio", 1.05))
        close_retest_tolerance = float(self.parameters.get("close_retest_tolerance", 0.01))
        min_rejection_ratio = float(self.parameters.get("min_rejection_ratio", 0.25))
        failed_break_rejection_ratio = float(
            self.parameters.get("failed_break_rejection_ratio", 0.35)
        )
        signal_cooldown_bars = int(self.parameters.get("signal_cooldown_bars", 4))
        confirm_window_bars = int(self.parameters.get("confirm_window_bars", 5))
        enable_watch_signals = bool(self.parameters.get("enable_watch_signals", True))
        enable_close_retest_watch = bool(self.parameters.get("enable_close_retest_watch", False))
        stop_buffer_pct = float(self.parameters.get("stop_buffer_pct", 0.012))
        max_stop_pct = float(self.parameters.get("max_stop_pct", 0.08))
        tp1_r = float(self.parameters.get("tp1_r", 0.6))
        tp2_r = float(self.parameters.get("tp2_r", 1.0))
        tp3_r = float(self.parameters.get("tp3_r", 1.6))
        trend_ma = int(self.parameters.get("trend_ma", 20))
        trend_slope_bars = int(self.parameters.get("trend_slope_bars", 5))
        rsi_period = int(self.parameters.get("rsi_period", 14))
        min_history_bars = int(
            self.parameters.get("min_history_bars", max(30, trend_ma + trend_slope_bars))
        )
        if len(frame) < min_history_bars:
            return []

        frame["rsi"] = rsi(frame["close"], rsi_period)
        confirmed = self._confirm_pending_top(
            frame=frame,
            symbol=context.symbol,
            timeframe=context.timeframe,
        )
        if confirmed is not None:
            return [confirmed]

        working = frame.tail(lookback).copy()
        peaks = _find_price_peaks(working, peak_window=peak_window, merge_bars=peak_merge_bars)
        recent_candidate = _recent_new_high_candidate(
            working,
            peak_window=peak_window,
            signal_age_bars=signal_age_bars,
            min_peak_distance=min_peak_distance,
        )
        if recent_candidate is None:
            recent_candidate = _recent_close_retest_candidate(
                working,
                peak_window=peak_window,
                signal_age_bars=signal_age_bars,
                min_peak_distance=min_peak_distance,
                close_retest_tolerance=close_retest_tolerance,
            )
        peaks = _merge_recent_candidate(peaks, recent_candidate)
        if len(peaks) < 2:
            return []

        current_peak = peaks[-1]
        previous_peak = _prior_momentum_reference(
            working,
            current_peak=current_peak,
            reference_lookback=reference_lookback,
        )
        if previous_peak is None:
            previous_candidates = [
                peak for peak in peaks[:-1] if peak.price_index <= current_peak.price_index - min_peak_distance
            ]
            if not previous_candidates:
                return []
            previous_peak = previous_candidates[-1]
        if current_peak.price_index - previous_peak.price_index < min_peak_distance:
            return []
        current_peak_age = len(working) - 1 - current_peak.price_index
        prior_window = working.iloc[max(0, current_peak.price_index - reference_lookback) : current_peak.price_index]
        if prior_window.empty:
            return []
        previous_close_high = float(prior_window["close"].max())
        new_high_pct = current_peak.price_high / previous_peak.price_high - 1
        rsi_drop = previous_peak.rsi_high - current_peak.price_bar_rsi
        volume_ratio = current_peak.price_bar_volume / previous_peak.volume_high
        current_bar = working.iloc[current_peak.price_index]
        current_range = float(current_bar["high"] - current_bar["low"])
        rejection_ratio = (
            float((current_bar["high"] - current_bar["close"]) / current_range)
            if current_range > 0
            else 0.0
        )
        price_higher_high = new_high_pct >= min_new_high_pct
        near_prior_close_high = current_peak.price_high >= previous_close_high * (
            1 - close_retest_tolerance
        )
        setup = _classify_bearish_divergence(
            price_higher_high=price_higher_high,
            near_prior_close_high=near_prior_close_high,
            rsi_drop=rsi_drop,
            min_rsi_drop=min_rsi_drop,
            rsi_lag_drop=rsi_lag_drop,
            volume_ratio=volume_ratio,
            max_volume_ratio=max_volume_ratio,
            volume_expansion_ratio=volume_expansion_ratio,
            new_high_pct=new_high_pct,
        )
        trend_up = _is_uptrend(working.iloc[: current_peak.end + 1], trend_ma, trend_slope_bars)
        current_rsi_hot_enough = current_peak.rsi_high >= min_rsi
        latest_peak_confirmed = 0 <= current_peak_age <= signal_age_bars
        failed_breakout = (
            setup is not None
            and setup.kind == "volume_dry_new_high"
            and rejection_ratio >= failed_break_rejection_ratio
            and float(current_bar["close"]) < previous_close_high
        )
        failure_level = max(
            previous_close_high,
            float(current_bar["low"] + (current_bar["high"] - current_bar["low"]) * 0.5),
        )
        zone_low = min(previous_close_high, failure_level, float(current_bar["close"]))
        zone_high = current_peak.price_high
        confirmation_level = zone_low
        metadata: dict[str, object] = {}
        if setup is not None:
            metadata = {
                "divergence_kind": setup.kind,
                "top_phase": "failed_breakout" if failed_breakout else "divergence_warning",
                "previous_peak_time": str(working.index[previous_peak.price_index]),
                "current_peak_time": str(working.index[current_peak.price_index]),
                "previous_peak_high": previous_peak.price_high,
                "current_peak_high": current_peak.price_high,
                "previous_close_high": previous_close_high,
                "top_zone_low": zone_low,
                "top_zone_high": zone_high,
                "failure_level": failure_level,
                "confirmation_level": confirmation_level,
                "previous_peak_rsi": previous_peak.rsi_high,
                "current_peak_rsi": current_peak.price_bar_rsi,
                "previous_peak_volume": previous_peak.volume_high,
                "current_peak_volume": current_peak.price_bar_volume,
                "current_peak_age_bars": current_peak_age,
                "new_high_pct": new_high_pct,
                "rsi_drop": rsi_drop,
                "volume_ratio": volume_ratio,
                "rejection_ratio": rejection_ratio,
                "near_prior_close_high": setup.near_prior_close_high,
                "price_higher_high": setup.price_higher_high,
                "volume_dry": setup.volume_dry,
                "volume_expands": setup.volume_expands,
            }

        if (
            trend_up
            and setup is not None
            and current_rsi_hot_enough
            and latest_peak_confirmed
        ):
            signal_side = SignalSide.SHORT if failed_breakout else SignalSide.WATCH
            setup_key = f"{signal_side.value}:{setup.kind}"
            if setup.kind == "near_close_high_volume_dry" and not enable_close_retest_watch:
                return []
            if signal_side == SignalSide.WATCH and not enable_watch_signals:
                return []
            if signal_side == SignalSide.WATCH and rejection_ratio < min_rejection_ratio:
                return []
            if self._is_in_cooldown(
                frame=frame,
                symbol=context.symbol,
                timeframe=context.timeframe,
                setup_kind=setup_key,
                cooldown_bars=signal_cooldown_bars,
            ):
                return []
            self._last_signal_time[(context.symbol, context.timeframe, setup_key)] = pd.Timestamp(
                frame.index[-1]
            )
            if signal_side == SignalSide.WATCH:
                self._pending_tops[(context.symbol, context.timeframe, setup.kind)] = PendingTop(
                    setup=setup,
                    timestamp=pd.Timestamp(frame.index[-1]),
                    peak_high=current_peak.price_high,
                    signal_close=float(frame["close"].iloc[-1]),
                    failure_level=failure_level,
                    confirmation_level=confirmation_level,
                    expires_at_index=len(frame) - 1 + confirm_window_bars,
                    metadata=metadata,
                )
            else:
                plan = _build_trade_plan(
                    frame=working,
                    entry_price=float(frame["close"].iloc[-1]),
                    zone_high=zone_high,
                    zone_low=zone_low,
                    failure_level=failure_level,
                    buffer_pct=stop_buffer_pct,
                    max_stop_pct=max_stop_pct,
                    tp1_r=tp1_r,
                    tp2_r=tp2_r,
                    tp3_r=tp3_r,
                )
                if plan is not None:
                    metadata = {**metadata, **_trade_plan_metadata(plan)}
            return [
                Signal(
                    strategy=self.name,
                    symbol=context.symbol,
                    timeframe=context.timeframe,
                    side=signal_side,
                    reason=(
                        f"Failed breakout confirmed: {setup.reason}"
                        if signal_side == SignalSide.SHORT
                        else f"Top warning: {setup.reason}"
                    ),
                    confidence=setup.confidence if signal_side == SignalSide.SHORT else setup.confidence - 0.08,
                    price=float(frame["close"].iloc[-1]),
                    timestamp=frame.index[-1].to_pydatetime(),
                    metadata=metadata,
                )
            ]
        return []

    def _confirm_pending_top(
        self,
        frame: pd.DataFrame,
        symbol: str,
        timeframe: str,
    ) -> Signal | None:
        pending_items = [
            (key, pending)
            for key, pending in self._pending_tops.items()
            if key[0] == symbol and key[1] == timeframe
        ]
        if not pending_items:
            return None
        current_index = len(frame) - 1
        current_time = pd.Timestamp(frame.index[-1])
        close = float(frame["close"].iloc[-1])
        current_bar = frame.iloc[-1]
        current_range = float(current_bar["high"] - current_bar["low"])
        rejection_ratio = (
            float((current_bar["high"] - current_bar["close"]) / current_range)
            if current_range > 0
            else 0.0
        )
        retest_rejection_ratio = float(self.parameters.get("retest_rejection_ratio", 0.4))
        confirm_break_buffer_pct = float(self.parameters.get("confirm_break_buffer_pct", 0.0))
        for pending_key, pending in sorted(pending_items, key=lambda item: item[1].timestamp):
            if current_time <= pending.timestamp:
                continue
            if current_index > pending.expires_at_index:
                self._pending_tops.pop(pending_key, None)
                continue
            if pending.setup.kind == "near_close_high_volume_dry":
                continue

            breaks_zone_floor = close <= pending.confirmation_level * (1 - confirm_break_buffer_pct)
            retests_and_rejects = (
                float(current_bar["high"]) >= pending.failure_level
                and close <= pending.signal_close
                and rejection_ratio >= retest_rejection_ratio
            )
            if not breaks_zone_floor and not retests_and_rejects:
                continue

            self._pending_tops.pop(pending_key, None)
            metadata = {
                **pending.metadata,
                "top_phase": "failed_breakout_confirmed_after_warning",
                "confirmation_trigger": "zone_floor_break" if breaks_zone_floor else "retest_rejection",
                "confirmation_rejection_ratio": rejection_ratio,
                "watch_time": str(pending.timestamp),
                "watch_close": pending.signal_close,
            }
            plan = _build_trade_plan(
                frame=frame,
                entry_price=close,
                zone_high=pending.peak_high,
                zone_low=float(metadata["top_zone_low"]),
                failure_level=pending.failure_level,
                buffer_pct=float(self.parameters.get("stop_buffer_pct", 0.012)),
                max_stop_pct=float(self.parameters.get("max_stop_pct", 0.08)),
                tp1_r=float(self.parameters.get("tp1_r", 0.6)),
                tp2_r=float(self.parameters.get("tp2_r", 1.0)),
                tp3_r=float(self.parameters.get("tp3_r", 1.6)),
            )
            if plan is not None:
                metadata = {**metadata, **_trade_plan_metadata(plan)}
            return Signal(
                strategy=self.name,
                symbol=symbol,
                timeframe=timeframe,
                side=SignalSide.SHORT,
                reason=f"Failed breakout confirmed after warning: {pending.setup.reason}",
                confidence=min(0.92, pending.setup.confidence + 0.04),
                price=close,
                timestamp=frame.index[-1].to_pydatetime(),
                metadata=metadata,
            )
        return None

    def _is_in_cooldown(
        self,
        frame: pd.DataFrame,
        symbol: str,
        timeframe: str,
        setup_kind: str,
        cooldown_bars: int,
    ) -> bool:
        if cooldown_bars <= 0:
            return False
        key = (symbol, timeframe, setup_kind)
        last_signal_time = self._last_signal_time.get(key)
        if last_signal_time is None or last_signal_time not in frame.index:
            return False
        bars_since = len(frame) - 1 - frame.index.get_loc(last_signal_time)
        return bool(bars_since <= cooldown_bars)


class StateMachineRsiBearishDivergenceStrategy(Strategy):
    """State-machine top model: divergence warns, failed retest triggers."""

    def __init__(self, **parameters: object) -> None:
        super().__init__(name="rsi_bearish_divergence", parameters=parameters)
        self._last_signal_time: dict[tuple[str, str, str], pd.Timestamp] = {}
        self._traded_setups: set[tuple[str, str, str]] = set()

    def evaluate(self, context: StrategyContext) -> list[Signal]:
        frame = context.frame.copy()
        params = self._params()
        min_history = max(
            params["lookback_high"],
            params["ema_slow"] + params["ema_slope_period"],
            params["volume_ma_length"] + params["pivot_left"] + params["pivot_right"],
        )
        if len(frame) < min_history:
            return []
        analysis_lookback = max(
            int(params["lookback_high"]) + int(params["max_pivot_distance"]) + int(params["retest_window"]) + 60,
            min_history + 60,
        )
        frame = frame.tail(analysis_lookback).copy()

        frame["ema_fast"] = ema(frame["close"], params["ema_fast"])
        frame["ema_mid"] = ema(frame["close"], params["ema_mid"])
        frame["ema_slow"] = ema(frame["close"], params["ema_slow"])
        frame["rsi"] = rsi(frame["close"], params["rsi_length"])
        frame["atr"] = atr(frame, params["atr_length"])
        frame["volume_ma"] = moving_average(frame["volume"], params["volume_ma_length"])
        frame["adx"] = adx(frame, params["adx_length"])
        frame = frame.join(macd(frame["close"], params["macd_fast"], params["macd_slow"], params["macd_signal"]))

        model = self._latest_top_model(frame, params)
        if model is None:
            return []

        metadata = self._metadata(frame, model)
        latest_time = pd.Timestamp(frame.index[-1])
        if model.failed_retest and model.volume_climax and model.weak_close and model.score >= params["trade_score"]:
            setup_id = str(frame.index[model.ph2.price_index])
            traded_key = (context.symbol, context.timeframe, setup_id)
            if traded_key in self._traded_setups:
                return []
            plan = self._entry_plan(frame, model, params)
            if not plan or plan["reward_r_2"] < params["min_reward_risk"]:
                return []
            metadata = {**metadata, **plan}
            key = (
                context.symbol,
                context.timeframe,
                f"short:{frame.index[model.ph2.price_index]}:{frame.index[model.break_index]}",
            )
            if self._in_cooldown(frame, key, params["signal_cooldown_bars"]):
                return []
            self._last_signal_time[key] = latest_time
            self._traded_setups.add(traded_key)
            return [
                Signal(
                    strategy=self.name,
                    symbol=context.symbol,
                    timeframe=context.timeframe,
                    side=SignalSide.SHORT,
                    reason=f"Top confirmed: {model.phase}",
                    confidence=model.confidence,
                    price=float(frame["close"].iloc[-1]),
                    timestamp=frame.index[-1].to_pydatetime(),
                    metadata=metadata,
                )
            ]

        if model.score >= params["warning_score"]:
            key = (context.symbol, context.timeframe, f"watch:{model.phase}:{frame.index[model.ph2.price_index]}")
            if self._in_cooldown(frame, key, params["signal_cooldown_bars"]):
                return []
            self._last_signal_time[key] = latest_time
            return [
                Signal(
                    strategy=self.name,
                    symbol=context.symbol,
                    timeframe=context.timeframe,
                    side=SignalSide.WATCH,
                    reason=f"Top state: {model.phase}",
                    confidence=max(0.45, model.confidence - 0.12),
                    price=float(frame["close"].iloc[-1]),
                    timestamp=frame.index[-1].to_pydatetime(),
                    metadata=metadata,
                )
            ]
        return []

    def _params(self) -> dict[str, int | float | bool]:
        return {
            "ema_fast": int(self.parameters.get("ema_fast", 20)),
            "ema_mid": int(self.parameters.get("ema_mid", 50)),
            "ema_slow": int(self.parameters.get("ema_slow", 80)),
            "ema_slope_period": int(self.parameters.get("ema_slope_period", 5)),
            "lookback_high": int(self.parameters.get("lookback_high", 80)),
            "high_zone_ratio": float(self.parameters.get("high_zone_ratio", 0.85)),
            "pivot_left": int(self.parameters.get("pivot_left", 3)),
            "pivot_right": int(self.parameters.get("pivot_right", 3)),
            "min_pivot_distance": int(self.parameters.get("min_pivot_distance", 4)),
            "max_pivot_distance": int(self.parameters.get("max_pivot_distance", 80)),
            "min_price_higher_high": float(self.parameters.get("min_price_higher_high", 0.005)),
            "rsi_length": int(self.parameters.get("rsi_length", 14)),
            "rsi_min_first_peak": float(self.parameters.get("rsi_min_first_peak", 60)),
            "min_rsi_drop": float(self.parameters.get("min_rsi_drop", 3)),
            "macd_fast": int(self.parameters.get("macd_fast", 12)),
            "macd_slow": int(self.parameters.get("macd_slow", 26)),
            "macd_signal": int(self.parameters.get("macd_signal", 9)),
            "volume_ma_length": int(self.parameters.get("volume_ma_length", 20)),
            "volume_multiplier": float(self.parameters.get("volume_multiplier", 1.2)),
            "max_body_gain": float(self.parameters.get("max_body_gain", 0.01)),
            "upper_shadow_ratio": float(self.parameters.get("upper_shadow_ratio", 0.4)),
            "atr_length": int(self.parameters.get("atr_length", 14)),
            "break_atr_multiplier": float(self.parameters.get("break_atr_multiplier", 0.3)),
            "retest_window": int(self.parameters.get("retest_window", 20)),
            "retest_tolerance": float(self.parameters.get("retest_tolerance", 0.03)),
            "require_volume_shrink": bool(self.parameters.get("require_volume_shrink", False)),
            "followthrough_bars": int(self.parameters.get("followthrough_bars", 2)),
            "setup_invalidation_pct": float(self.parameters.get("setup_invalidation_pct", 0.03)),
            "adx_length": int(self.parameters.get("adx_length", 14)),
            "max_adx": float(self.parameters.get("max_adx", 80)),
            "impulse_lookback": int(self.parameters.get("impulse_lookback", 24)),
            "min_impulse_return": float(self.parameters.get("min_impulse_return", 0.12)),
            "stop_atr_buffer": float(self.parameters.get("stop_atr_buffer", 0.3)),
            "min_reward_risk": float(self.parameters.get("min_reward_risk", 0.8)),
            "warning_score": int(self.parameters.get("warning_score", 6)),
            "strong_score": int(self.parameters.get("strong_score", 9)),
            "trade_score": int(self.parameters.get("trade_score", 10)),
            "signal_cooldown_bars": int(self.parameters.get("signal_cooldown_bars", 4)),
        }

    def _latest_top_model(self, frame: pd.DataFrame, params: dict[str, int | float | bool]) -> TopModel | None:
        left = int(params["pivot_left"])
        right = int(params["pivot_right"])
        peaks = _find_price_peaks(frame, peak_window=left, merge_bars=2)
        peaks = [peak for peak in peaks if peak.price_index <= len(frame) - 1 - right]
        if len(peaks) < 2:
            return None
        lows = self._pivot_lows(frame, left, right)
        latest_model: TopModel | None = None
        for ph2 in peaks[-8:]:
            candidates = [
                ph1
                for ph1 in peaks
                if int(params["min_pivot_distance"])
                <= ph2.price_index - ph1.price_index
                <= int(params["max_pivot_distance"])
            ]
            for ph1 in candidates[-4:]:
                model = self._build_model(frame, ph1, ph2, lows, params)
                if model is not None and (latest_model is None or model.retest_index >= latest_model.retest_index):
                    latest_model = model
        return latest_model

    def _build_model(
        self,
        frame: pd.DataFrame,
        ph1: Peak,
        ph2: Peak,
        lows: list[int],
        params: dict[str, int | float | bool],
    ) -> TopModel | None:
        price_higher_high = ph2.price_high >= ph1.price_high * (1 + float(params["min_price_higher_high"]))
        rsi_drop = ph1.price_bar_rsi - ph2.price_bar_rsi
        rsi_divergence = (
            price_higher_high
            and rsi_drop >= float(params["min_rsi_drop"])
            and ph1.price_bar_rsi >= float(params["rsi_min_first_peak"])
        )
        if not rsi_divergence:
            return None
        later_high = frame["high"].iloc[ph2.price_index + 1 :].max()
        if not pd.isna(later_high) and float(later_high) > ph2.price_high * (
            1 + float(params["setup_invalidation_pct"])
        ):
            return None

        high_zone = self._high_zone(frame, ph2.price_index, params)
        uptrend = self._uptrend(frame, ph2.price_index, params)
        if not high_zone or not uptrend:
            return None
        adx_value = frame["adx"].iloc[ph2.price_index]
        if not pd.isna(adx_value) and float(adx_value) > float(params["max_adx"]):
            return None

        macd_weak = bool(
            frame["macd_hist"].iloc[ph2.price_index] < frame["macd_hist"].iloc[ph1.price_index]
            or frame["macd_dif"].iloc[ph2.price_index] < frame["macd_dif"].iloc[ph1.price_index]
        )
        volume_climax, weak_close = self._volume_stall(frame, ph2, params)
        support_level = self._last_support_level(frame, lows, ph2.price_index)
        if support_level is None:
            return None
        break_index, break_level = self._breakdown(frame, ph2.price_index, support_level, params)
        if break_index is None:
            phase = "distribution" if volume_climax and weak_close else "warning"
            score = self._score(high_zone, uptrend, True, macd_weak, volume_climax, weak_close, False, False, False)
            return self._model(phase, score, ph1, ph2, support_level, ph2.price_high, ph2.price_high, ph2.price_index, ph2.price_index, rsi_drop, macd_weak, volume_climax, weak_close, False, False, False, high_zone, uptrend)

        failed = self._failed_retest(frame, break_index, break_level, params)
        if failed is None:
            followthrough = self._breakdown_followthrough(frame, break_index, break_level, params)
            if followthrough is not None:
                retest_index, retest_high, retest_low, volume_shrink = followthrough
                score = self._score(high_zone, uptrend, True, macd_weak, volume_climax, weak_close, True, True, volume_shrink)
                return self._model("breakdown_followthrough", score, ph1, ph2, break_level, retest_high, retest_low, break_index, retest_index, rsi_drop, macd_weak, volume_climax, weak_close, True, True, volume_shrink, high_zone, uptrend)
            score = self._score(high_zone, uptrend, True, macd_weak, volume_climax, weak_close, True, False, False)
            return self._model("breakdown", score, ph1, ph2, break_level, ph2.price_high, ph2.price_high, break_index, break_index, rsi_drop, macd_weak, volume_climax, weak_close, True, False, False, high_zone, uptrend)

        retest_index, retest_high, retest_low, volume_shrink = failed
        score = self._score(high_zone, uptrend, True, macd_weak, volume_climax, weak_close, True, True, volume_shrink)
        return self._model("failed_retest", score, ph1, ph2, break_level, retest_high, retest_low, break_index, retest_index, rsi_drop, macd_weak, volume_climax, weak_close, True, True, volume_shrink, high_zone, uptrend)

    def _model(
        self,
        phase: str,
        score: int,
        ph1: Peak,
        ph2: Peak,
        break_level: float,
        retest_high: float,
        retest_low: float,
        break_index: int,
        retest_index: int,
        rsi_drop: float,
        macd_weak: bool,
        volume_climax: bool,
        weak_close: bool,
        breakdown: bool,
        failed_retest: bool,
        retest_volume_shrink: bool,
        high_zone: bool,
        uptrend: bool,
    ) -> TopModel:
        confidence = min(0.95, 0.35 + score / 20)
        return TopModel(phase, score, confidence, ph1, ph2, break_level, retest_high, retest_low, break_index, retest_index, rsi_drop, macd_weak, volume_climax, weak_close, breakdown, failed_retest, retest_volume_shrink, high_zone, uptrend)

    def _score(
        self,
        high_zone: bool,
        uptrend: bool,
        rsi_divergence: bool,
        macd_weak: bool,
        volume_climax: bool,
        weak_close: bool,
        breakdown: bool,
        failed_retest: bool,
        retest_volume_shrink: bool,
    ) -> int:
        return (
            int(high_zone)
            + int(uptrend)
            + (3 if rsi_divergence else 0)
            + int(macd_weak)
            + int(volume_climax)
            + (2 if weak_close else 0)
            + (2 if breakdown else 0)
            + (3 if failed_retest else 0)
            + int(retest_volume_shrink)
        )

    def _high_zone(self, frame: pd.DataFrame, index: int, params: dict[str, int | float | bool]) -> bool:
        start = max(0, index - int(params["lookback_high"]) + 1)
        rolling_high = float(frame["high"].iloc[start : index + 1].max())
        return bool(frame["close"].iloc[index] >= rolling_high * float(params["high_zone_ratio"]))

    def _uptrend(self, frame: pd.DataFrame, index: int, params: dict[str, int | float | bool]) -> bool:
        slope_period = int(params["ema_slope_period"])
        if index < slope_period:
            return False
        fast = frame["ema_fast"].iloc[index]
        mid = frame["ema_mid"].iloc[index]
        slow = frame["ema_slow"].iloc[index]
        previous_mid = frame["ema_mid"].iloc[index - slope_period]
        if pd.isna(fast) or pd.isna(mid) or pd.isna(slow) or pd.isna(previous_mid):
            return False
        classic_uptrend = bool(fast > mid and mid > slow and mid > previous_mid)
        impulse_lookback = int(params["impulse_lookback"])
        if index < impulse_lookback:
            return classic_uptrend
        recent_low = float(frame["low"].iloc[index - impulse_lookback : index + 1].min())
        impulse_return = float(frame["close"].iloc[index] / recent_low - 1) if recent_low > 0 else 0.0
        previous_fast = frame["ema_fast"].iloc[max(0, index - int(params["ema_slope_period"]))]
        impulse_uptrend = bool(
            frame["close"].iloc[index] > fast
            and not pd.isna(previous_fast)
            and fast > previous_fast
            and impulse_return >= float(params["min_impulse_return"])
        )
        return classic_uptrend or impulse_uptrend

    def _volume_stall(self, frame: pd.DataFrame, peak: Peak, params: dict[str, int | float | bool]) -> tuple[bool, bool]:
        start = max(0, peak.price_index - 2)
        end = min(len(frame) - 1, peak.price_index + 2)
        region = frame.iloc[start : end + 1]
        volume_ma = frame["volume_ma"].iloc[peak.price_index]
        if pd.isna(volume_ma):
            return False, False
        volume_climax = bool(region["volume"].max() > float(volume_ma) * float(params["volume_multiplier"]))
        weak = False
        previous_high = float(frame["high"].iloc[:peak.price_index].max()) if peak.price_index > 0 else peak.price_high
        for _, bar in region.iterrows():
            candle_range = float(bar["high"] - bar["low"])
            upper_shadow_ratio = (
                float((bar["high"] - max(bar["open"], bar["close"])) / candle_range)
                if candle_range > 0
                else 0.0
            )
            body_gain = float((bar["close"] - bar["open"]) / bar["open"]) if bar["open"] else 0.0
            weak = weak or bool(
                bar["close"] <= bar["open"]
                or upper_shadow_ratio >= float(params["upper_shadow_ratio"])
                or (bar["high"] > previous_high and bar["close"] <= previous_high)
                or body_gain <= float(params["max_body_gain"])
            )
        return volume_climax, weak

    def _pivot_lows(self, frame: pd.DataFrame, left: int, right: int) -> list[int]:
        lows = frame["low"].reset_index(drop=True)
        indexes: list[int] = []
        for pos in range(left, len(lows) - right):
            center = lows.iloc[pos]
            if center <= lows.iloc[pos - left : pos].min() and center < lows.iloc[pos + 1 : pos + right + 1].min():
                indexes.append(pos)
        return indexes

    def _last_support_level(self, frame: pd.DataFrame, lows: list[int], peak_index: int) -> float | None:
        prior_lows = [index for index in lows if index < peak_index]
        if not prior_lows:
            return None
        return float(frame["low"].iloc[prior_lows[-1]])

    def _breakdown(
        self,
        frame: pd.DataFrame,
        peak_index: int,
        support_level: float,
        params: dict[str, int | float | bool],
    ) -> tuple[int | None, float]:
        for index in range(peak_index + 1, len(frame)):
            ema_break = frame["close"].iloc[index] < frame["ema_fast"].iloc[index]
            atr_value = frame["atr"].iloc[index]
            structure_break = (
                not pd.isna(atr_value)
                and frame["close"].iloc[index] < support_level - float(atr_value) * float(params["break_atr_multiplier"])
            )
            if ema_break or structure_break:
                level = min(float(frame["ema_fast"].iloc[index]), support_level)
                return index, level
        return None, support_level

    def _failed_retest(
        self,
        frame: pd.DataFrame,
        break_index: int,
        break_level: float,
        params: dict[str, int | float | bool],
    ) -> tuple[int, float, float, bool] | None:
        latest = len(frame) - 1
        if latest <= break_index or latest > break_index + int(params["retest_window"]):
            return None
        window = frame.iloc[break_index + 1 : latest + 1]
        if window.empty:
            return None
        retest_high = float(window["high"].max())
        retest_low = float(window["low"].min())
        retest_index = frame.index.get_loc(window["high"].idxmax())
        retest_volume = float(window.loc[window["high"].idxmax(), "volume"])
        break_volume = float(frame["volume"].iloc[break_index])
        volume_ma_latest = frame["volume_ma"].iloc[latest]
        volume_shrink = retest_volume < break_volume or (
            not pd.isna(volume_ma_latest) and retest_volume < float(volume_ma_latest)
        )
        if bool(params["require_volume_shrink"]) and not volume_shrink:
            return None
        failed_level = retest_high <= break_level * (1 + float(params["retest_tolerance"]))
        latest_close = float(frame["close"].iloc[latest])
        trigger = latest_close < float(frame["ema_fast"].iloc[latest]) and (
            latest_close < float(frame["low"].iloc[latest - 1]) or latest_close < retest_low * 1.01
        )
        if failed_level and trigger:
            return retest_index, retest_high, retest_low, volume_shrink
        return None

    def _breakdown_followthrough(
        self,
        frame: pd.DataFrame,
        break_index: int,
        break_level: float,
        params: dict[str, int | float | bool],
    ) -> tuple[int, float, float, bool] | None:
        latest = len(frame) - 1
        if latest <= break_index + int(params["followthrough_bars"]):
            return None
        if latest > break_index + int(params["retest_window"]):
            return None
        post_break = frame.iloc[break_index + 1 : latest + 1]
        if post_break.empty:
            return None
        atr_value = frame["atr"].iloc[latest]
        if pd.isna(atr_value):
            return None
        latest_close = float(frame["close"].iloc[latest])
        recent_low = float(post_break["low"].iloc[:-1].min()) if len(post_break) > 1 else float(frame["low"].iloc[break_index])
        lower_low = latest_close < recent_low or latest_close < break_level - float(atr_value) * 0.2
        below_fast = latest_close < float(frame["ema_fast"].iloc[latest])
        momentum_fades = float(frame["rsi"].iloc[latest]) < 55
        volume_ma_latest = frame["volume_ma"].iloc[latest]
        volume_shrink = float(frame["volume"].iloc[latest]) < float(frame["volume"].iloc[break_index]) or (
            not pd.isna(volume_ma_latest) and float(frame["volume"].iloc[latest]) < float(volume_ma_latest)
        )
        if below_fast and lower_low and momentum_fades:
            return latest, float(post_break["high"].max()), float(post_break["low"].min()), volume_shrink
        return None

    def _entry_plan(
        self,
        frame: pd.DataFrame,
        model: TopModel,
        params: dict[str, int | float | bool],
    ) -> dict[str, float | bool]:
        entry = float(frame["close"].iloc[-1])
        atr_value = float(frame["atr"].iloc[-1])
        stop = model.retest_high + atr_value * float(params["stop_atr_buffer"])
        ph2_stop = model.ph2.price_high + atr_value * 0.2
        stop_loss = min(max(stop, entry * 1.006), ph2_stop)
        risk = stop_loss - entry
        if risk <= 0:
            return {}
        ema_mid = float(frame["ema_mid"].iloc[-1])
        swing_low = self._recent_swing_low(frame, model.ph2.price_index)
        take_profit_1 = min(entry - risk * 0.8, ema_mid) if ema_mid < entry else entry - risk * 0.8
        take_profit_2 = min(entry - risk * 1.5, swing_low)
        take_profit_3 = entry - risk * 2.2
        reward_r_1 = (entry - take_profit_1) / risk
        reward_r_2 = (entry - take_profit_2) / risk
        reward_r_3 = (entry - take_profit_3) / risk
        return {
            "entry_aggressive": entry,
            "entry_limit": min(model.break_level * (1 + float(params["retest_tolerance"])), entry + risk * 0.25),
            "stop_loss": stop_loss,
            "take_profit_1": take_profit_1,
            "take_profit_2": take_profit_2,
            "take_profit_3": take_profit_3,
            "risk_per_unit": risk,
            "reward_r_1": reward_r_1,
            "reward_r_2": reward_r_2,
            "reward_r_3": reward_r_3,
            "stop_capped": stop > ph2_stop,
        }

    def _recent_swing_low(self, frame: pd.DataFrame, start_index: int) -> float:
        window = frame.iloc[max(0, start_index - 80) : len(frame)]
        return float(window["low"].min())

    def _metadata(self, frame: pd.DataFrame, model: TopModel) -> dict[str, object]:
        return {
            "top_phase": model.phase,
            "top_score": model.score,
            "divergence_kind": "rsi_top_state_machine",
            "previous_peak_time": str(frame.index[model.ph1.price_index]),
            "current_peak_time": str(frame.index[model.ph2.price_index]),
            "previous_peak_high": model.ph1.price_high,
            "current_peak_high": model.ph2.price_high,
            "previous_peak_rsi": model.ph1.price_bar_rsi,
            "current_peak_rsi": model.ph2.price_bar_rsi,
            "rsi_drop": model.rsi_drop,
            "macd_weakness": model.macd_weak,
            "volume_climax": model.volume_climax,
            "weak_close": model.weak_close,
            "structure_breakdown": model.breakdown,
            "failed_retest": model.failed_retest,
            "retest_volume_shrink": model.retest_volume_shrink,
            "break_level": model.break_level,
            "retest_high": model.retest_high,
            "retest_low": model.retest_low,
            "top_zone_low": model.break_level,
            "top_zone_high": model.ph2.price_high,
            "failure_level": model.break_level,
            "confirmation_level": model.break_level,
            "high_zone": model.high_zone,
            "uptrend": model.uptrend,
        }

    def _in_cooldown(
        self,
        frame: pd.DataFrame,
        key: tuple[str, str, str],
        cooldown_bars: int,
    ) -> bool:
        last_time = self._last_signal_time.get(key)
        if last_time is None or last_time not in frame.index:
            return False
        bars_since = len(frame) - 1 - frame.index.get_loc(last_time)
        return bool(bars_since <= cooldown_bars)


class RsiBearishDivergenceStrategy(Strategy):
    """Find stage tops inside a clear volume-backed uptrend, then plan a limit short."""

    def __init__(self, **parameters: object) -> None:
        super().__init__(name="rsi_bearish_divergence", parameters=parameters)
        self._last_signal_time: dict[tuple[str, str, str], pd.Timestamp] = {}
        self._traded_setups: set[tuple[str, str, str]] = set()

    def evaluate(self, context: StrategyContext) -> list[Signal]:
        frame = context.frame.copy()
        params = self._params()
        min_history = max(
            int(params["lookback"]),
            int(params["trend_lookback"]) + int(params["volume_ma_length"]),
            int(params["ema_fast"]) + int(params["ema_slope_bars"]),
            int(params["rsi_length"]) + int(params["pivot_left"]) + int(params["pivot_right"]),
        )
        if len(frame) < min_history:
            return []

        frame = frame.tail(int(params["analysis_lookback"])).copy()
        frame["ema_fast"] = ema(frame["close"], int(params["ema_fast"]))
        frame["rsi"] = rsi(frame["close"], int(params["rsi_length"]))
        frame["atr"] = atr(frame, int(params["atr_length"]))
        frame["volume_ma"] = moving_average(frame["volume"], int(params["volume_ma_length"]))
        frame = frame.join(macd(frame["close"]))

        structure = parse_wave_structure(
            frame,
            reversal_atr=float(params["wave_reversal_atr"]),
            min_leg_bars=int(params["wave_min_leg_bars"]),
            min_uptrend_highs=int(params["min_wave_tops"]),
        )
        latest_index = len(frame) - 1
        setup = self._latest_wave_structure_setup(frame, structure, params)
        if setup is None:
            return []
        previous_peak, current_peak, trend_start, trend_return, volume_ratio, setup_kind, setup_metrics = setup
        setup_id = f"{frame.index[current_peak.price_index]}"
        if (context.symbol, context.timeframe, setup_id) in self._traded_setups:
            return []
        if self._is_in_cooldown(context, frame, setup_id, int(params["signal_cooldown_bars"])):
            return []

        plan = self._limit_short_plan(frame, previous_peak, current_peak, params)
        if plan is None:
            return []

        self._traded_setups.add((context.symbol, context.timeframe, setup_id))
        self._last_signal_time[(context.symbol, context.timeframe, setup_id)] = pd.Timestamp(frame.index[-1])
        rsi_change = float(setup_metrics["rsi_change"])
        momentum_gap = float(setup_metrics["momentum_gap"])
        confidence = min(
            0.92,
            0.58
            + min(trend_return, 0.8) * 0.18
            + min(momentum_gap, 25) / 100
            + min(max(volume_ratio - 1, 0), 3) * 0.04,
        )
        metadata: dict[str, object] = {
            "divergence_kind": "trend_peak_rsi_divergence",
            "setup_kind": setup_kind,
            "top_phase": "limit_short_plan",
            "trend_start_time": str(frame.index[trend_start]),
            "previous_peak_time": str(frame.index[previous_peak.price_index]),
            "current_peak_time": str(frame.index[current_peak.price_index]),
            "previous_peak_close_high_time": str(frame.index[previous_peak.close_high_index]),
            "current_peak_close_high_time": str(frame.index[current_peak.close_high_index]),
            "previous_peak_high": previous_peak.price_high,
            "current_peak_high": current_peak.price_high,
            "previous_peak_close_high": previous_peak.close_high,
            "current_peak_close_high": current_peak.close_high,
            "previous_peak_rsi": previous_peak.rsi_high,
            "current_peak_rsi": current_peak.rsi_high,
            "previous_peak_close_high_rsi": previous_peak.close_high_rsi,
            "current_peak_close_high_rsi": current_peak.close_high_rsi,
            "rsi_drop": previous_peak.rsi_high - current_peak.rsi_high,
            "rsi_change": rsi_change,
            "momentum_gap": momentum_gap,
            "trend_return": trend_return,
            "trend_volume_ratio": volume_ratio,
            "current_peak_age_bars": latest_index - current_peak.price_index,
            "top_zone_low": plan["entry_limit"],
            "top_zone_high": current_peak.price_high,
            "failure_level": plan["entry_limit"],
            "confirmation_level": plan["entry_limit"],
            **setup_metrics,
            **plan,
        }
        return [
            Signal(
                strategy=self.name,
                symbol=context.symbol,
                timeframe=context.timeframe,
                side=SignalSide.SHORT,
                reason="Stage top RSI divergence in a volume-backed uptrend; place limit short near the peak",
                confidence=confidence,
                price=float(frame["close"].iloc[-1]),
                timestamp=frame.index[-1].to_pydatetime(),
                metadata=metadata,
            )
        ]

    def _params(self) -> dict[str, int | float]:
        return {
            "analysis_lookback": int(self.parameters.get("analysis_lookback", 260)),
            "lookback": int(self.parameters.get("lookback", 160)),
            "trend_lookback": int(self.parameters.get("trend_lookback", 48)),
            "min_trend_return": float(self.parameters.get("min_trend_return", 0.12)),
            "volume_ma_length": int(self.parameters.get("volume_ma_length", 20)),
            "trend_volume_multiplier": float(self.parameters.get("trend_volume_multiplier", 1.15)),
            "peak_volume_multiplier": float(self.parameters.get("peak_volume_multiplier", 1.05)),
            "ema_fast": int(self.parameters.get("ema_fast", 20)),
            "ema_slope_bars": int(self.parameters.get("ema_slope_bars", 6)),
            "pivot_left": int(self.parameters.get("pivot_left", 4)),
            "pivot_right": int(self.parameters.get("pivot_right", 3)),
            "peak_merge_bars": int(self.parameters.get("peak_merge_bars", 2)),
            "peak_cluster_bars": int(self.parameters.get("peak_cluster_bars", 5)),
            "wave_peak_window": int(self.parameters.get("wave_peak_window", 4)),
            "wave_confirm_bars": int(self.parameters.get("wave_confirm_bars", 2)),
            "wave_merge_bars": int(self.parameters.get("wave_merge_bars", 1)),
            "wave_reversal_atr": float(self.parameters.get("wave_reversal_atr", 1.6)),
            "wave_min_leg_bars": int(self.parameters.get("wave_min_leg_bars", 3)),
            "min_wave_tops": int(self.parameters.get("min_wave_tops", 3)),
            "min_pivot_distance": int(self.parameters.get("min_pivot_distance", 5)),
            "max_pivot_distance": int(self.parameters.get("max_pivot_distance", 80)),
            "min_price_higher_high": float(self.parameters.get("min_price_higher_high", 0.008)),
            "max_rsi_rise": float(self.parameters.get("max_rsi_rise", 2.0)),
            "max_rsi_price_efficiency": float(self.parameters.get("max_rsi_price_efficiency", 0.35)),
            "max_dif_rise": float(self.parameters.get("max_dif_rise", 0.0)),
            "max_dif_price_efficiency": float(self.parameters.get("max_dif_price_efficiency", 0.25)),
            "near_wave_top_pct": float(self.parameters.get("near_wave_top_pct", 0.08)),
            "close_breakout_min_pct": float(self.parameters.get("close_breakout_min_pct", 0.0)),
            "record_peak_reset_bars": int(self.parameters.get("record_peak_reset_bars", 120)),
            "enable_impulse_exhaustion": int(self.parameters.get("enable_impulse_exhaustion", 0)),
            "impulse_rsi_lookback": int(self.parameters.get("impulse_rsi_lookback", 48)),
            "impulse_min_rsi_peak_age": int(self.parameters.get("impulse_min_rsi_peak_age", 3)),
            "impulse_min_rsi_peak": float(self.parameters.get("impulse_min_rsi_peak", 68)),
            "impulse_min_rsi_fade": float(self.parameters.get("impulse_min_rsi_fade", 5)),
            "impulse_min_price_gain_after_rsi_peak": float(
                self.parameters.get("impulse_min_price_gain_after_rsi_peak", 0.04)
            ),
            "impulse_near_high_tolerance": float(self.parameters.get("impulse_near_high_tolerance", 0.01)),
            "rsi_length": int(self.parameters.get("rsi_length", 14)),
            "min_rsi_drop": float(self.parameters.get("min_rsi_drop", 3)),
            "min_first_peak_rsi": float(self.parameters.get("min_first_peak_rsi", 58)),
            "signal_age_bars": int(self.parameters.get("signal_age_bars", 8)),
            "setup_invalidation_pct": float(self.parameters.get("setup_invalidation_pct", 0.025)),
            "atr_length": int(self.parameters.get("atr_length", 14)),
            "entry_retrace": float(self.parameters.get("entry_retrace", 0.55)),
            "stop_atr_buffer": float(self.parameters.get("stop_atr_buffer", 0.35)),
            "leverage_assumption": float(self.parameters.get("leverage_assumption", 3)),
            "max_margin_loss": float(self.parameters.get("max_margin_loss", 0.06)),
            "target_reward_r": float(self.parameters.get("target_reward_r", 3.0)),
            "signal_cooldown_bars": int(self.parameters.get("signal_cooldown_bars", 12)),
        }

    def _close_breakout_candidate(
        self,
        frame: pd.DataFrame,
        confirmed_peaks: list[Peak],
        params: dict[str, int | float],
    ) -> Peak | None:
        """Treat a fresh close above a prior peak as a tradable, not-yet-confirmed top candidate."""
        if not confirmed_peaks:
            return None
        latest_index = len(frame) - 1
        min_distance = int(params["min_pivot_distance"])
        prior_peaks = [
            peak
            for peak in confirmed_peaks
            if latest_index - peak.price_index >= min_distance
        ]
        if not prior_peaks:
            return None
        reset_bars = int(params["record_peak_reset_bars"])
        if reset_bars > 0:
            prior_peaks = [
                peak for peak in prior_peaks if latest_index - peak.price_index <= reset_bars
            ]
        if not prior_peaks:
            return None
        reference_high = max(peak.close_high for peak in prior_peaks)
        latest_close = float(frame["close"].iloc[-1])
        previous_close = float(frame["close"].iloc[-2])
        breakout_min_pct = float(params["close_breakout_min_pct"])
        if latest_close < reference_high * (1 + breakout_min_pct):
            return None
        if previous_close >= reference_high * (1 + breakout_min_pct):
            return None
        return _build_peak(frame, latest_index, int(params["pivot_left"]))

    def _latest_wave_structure_setup(
        self,
        frame: pd.DataFrame,
        structure: WaveStructure,
        params: dict[str, int | float],
    ) -> tuple[Peak, Peak, int, float, float, str, dict[str, float]] | None:
        if not structure.is_uptrend or structure.previous_high is None or structure.latest_high is None:
            return None
        latest_index = len(frame) - 1
        current_wave = structure.latest_high
        previous_wave = structure.previous_high
        if latest_index - current_wave.index > int(params["signal_age_bars"]):
            return None
        if current_wave.close < previous_wave.close * (
            1 + float(params["min_price_higher_high"])
        ):
            return None
        if frame["close"].iloc[-1] < current_wave.price * (1 - float(params["near_wave_top_pct"])):
            return None

        previous_peak = self._peak_from_wave_point(frame, previous_wave, params)
        current_peak = self._peak_from_wave_point(frame, current_wave, params)
        trend = self._trend_context(frame, current_wave.index, params)
        if trend is None:
            return None
        metrics = self._wave_momentum_metrics(frame, previous_wave, current_wave, params)
        if metrics is None:
            return None
        trend_start, trend_return, volume_ratio = trend
        return (
            previous_peak,
            current_peak,
            trend_start,
            trend_return,
            volume_ratio,
            "wave_structure_momentum_weakness",
            metrics,
        )

    def _peak_from_wave_point(
        self,
        frame: pd.DataFrame,
        point: WavePoint,
        params: dict[str, int | float],
    ) -> Peak:
        return _build_peak(frame, point.index, int(params["wave_peak_window"]))

    def _wave_momentum_metrics(
        self,
        frame: pd.DataFrame,
        previous_peak: WavePoint,
        current_peak: WavePoint,
        params: dict[str, int | float],
    ) -> dict[str, float] | None:
        distance = max(current_peak.index - previous_peak.index, 1)
        price_gain_pct = current_peak.close / previous_peak.close - 1
        if price_gain_pct < float(params["min_price_higher_high"]):
            return None

        previous_rsi = previous_peak.rsi
        current_rsi = current_peak.rsi
        previous_dif = previous_peak.dif
        current_dif = current_peak.dif
        if pd.isna(previous_dif) or pd.isna(current_dif):
            return None

        rsi_change = current_rsi - previous_rsi
        dif_change = current_dif - previous_dif
        rsi_price_efficiency = rsi_change / max(price_gain_pct * 100, 0.01)
        dif_scale = max(abs(previous_dif), abs(current_dif), 0.000001)
        dif_change_pct = dif_change / dif_scale
        dif_price_efficiency = dif_change_pct / max(price_gain_pct, 0.0001)
        rsi_weak = (
            rsi_change <= float(params["max_rsi_rise"])
            or rsi_price_efficiency <= float(params["max_rsi_price_efficiency"])
        )
        dif_weak = (
            dif_change <= float(params["max_dif_rise"])
            or dif_price_efficiency <= float(params["max_dif_price_efficiency"])
        )
        if not (rsi_weak or dif_weak):
            return None
        momentum_gap = max(price_gain_pct * 100 - max(rsi_change, 0), 0)
        return {
            "price_gain_pct": price_gain_pct,
            "price_slope_pct_per_bar": price_gain_pct / distance,
            "rsi_change": rsi_change,
            "rsi_slope_points_per_bar": rsi_change / distance,
            "rsi_price_efficiency": rsi_price_efficiency,
            "previous_peak_dif": previous_dif,
            "current_peak_dif": current_dif,
            "dif_change": dif_change,
            "dif_change_pct": dif_change_pct,
            "dif_price_efficiency": dif_price_efficiency,
            "momentum_gap": momentum_gap,
            "rsi_weak": float(rsi_weak),
            "dif_weak": float(dif_weak),
        }

    def _latest_setup(
        self,
        frame: pd.DataFrame,
        peaks: list[Peak],
        params: dict[str, int | float],
    ) -> tuple[Peak, Peak, int, float, float, str, dict[str, float]] | None:
        latest_index = len(frame) - 1
        for current_peak in reversed(peaks):
            if latest_index - current_peak.price_index > int(params["signal_age_bars"]):
                continue
            later_high = frame["high"].iloc[current_peak.price_index + 1 :].max()
            if not pd.isna(later_high) and float(later_high) > current_peak.price_high * (
                1 + float(params["setup_invalidation_pct"])
            ):
                continue
            previous_peak = self._record_peak_before(peaks, current_peak, params)
            if previous_peak is None:
                continue
            if current_peak.close_high < previous_peak.close_high * (
                1 + float(params["min_price_higher_high"])
            ):
                continue
            if previous_peak.rsi_high < float(params["min_first_peak_rsi"]):
                continue
            if self._slope_divergence_metrics(previous_peak, current_peak, params) is None:
                continue
            trend = self._trend_context(frame, current_peak.price_index, params)
            if trend is None:
                continue
            trend_start, trend_return, volume_ratio = trend
            return previous_peak, current_peak, trend_start, trend_return, volume_ratio, "peak_slope_divergence", {}
        return None

    def _latest_impulse_exhaustion_setup(
        self,
        frame: pd.DataFrame,
        params: dict[str, int | float],
    ) -> tuple[Peak, Peak, int, float, float, str, dict[str, float]] | None:
        lookback = int(params["impulse_rsi_lookback"])
        min_age = int(params["impulse_min_rsi_peak_age"])
        latest_index = len(frame) - 1
        if latest_index < lookback or lookback <= min_age + 3:
            return None
        window_start = latest_index - lookback + 1
        window = frame.iloc[window_start : latest_index + 1]
        prior_rsi_window = frame.iloc[window_start : latest_index - min_age + 1]
        if prior_rsi_window.empty:
            return None

        latest_close = float(frame["close"].iloc[-1])
        recent_close_high = float(window["close"].max())
        if latest_close < recent_close_high * (1 - float(params["impulse_near_high_tolerance"])):
            return None

        rsi_peak_label = prior_rsi_window["rsi"].idxmax()
        rsi_peak_index = frame.index.get_loc(rsi_peak_label)
        rsi_peak = float(frame["rsi"].iloc[rsi_peak_index])
        current_rsi = float(frame["rsi"].iloc[-1])
        if rsi_peak < float(params["impulse_min_rsi_peak"]):
            return None
        rsi_fade = rsi_peak - current_rsi
        if rsi_fade < float(params["impulse_min_rsi_fade"]):
            return None

        rsi_peak_close = float(frame["close"].iloc[rsi_peak_index])
        if rsi_peak_close <= 0:
            return None
        price_gain_after_rsi_peak = latest_close / rsi_peak_close - 1
        if price_gain_after_rsi_peak < float(params["impulse_min_price_gain_after_rsi_peak"]):
            return None

        current_peak = _build_peak(frame, latest_index, int(params["pivot_left"]))
        previous_peak = _build_peak(frame, rsi_peak_index, int(params["pivot_left"]))
        trend = self._trend_context(frame, latest_index, params)
        if trend is None:
            return None
        trend_start, trend_return, volume_ratio = trend
        return (
            previous_peak,
            current_peak,
            trend_start,
            trend_return,
            volume_ratio,
            "impulse_rsi_exhaustion",
            {
                "impulse_rsi_peak": rsi_peak,
                "impulse_current_rsi": current_rsi,
                "impulse_rsi_fade": rsi_fade,
                "impulse_price_gain_after_rsi_peak": price_gain_after_rsi_peak,
                "impulse_rsi_peak_time": str(frame.index[rsi_peak_index]),
            },
        )

    def _record_peak_before(
        self,
        peaks: list[Peak],
        current_peak: Peak,
        params: dict[str, int | float],
    ) -> Peak | None:
        min_distance = int(params["min_pivot_distance"])
        max_distance = int(params["max_pivot_distance"])
        reset_bars = int(params["record_peak_reset_bars"])
        max_distance = min(max_distance, reset_bars) if reset_bars > 0 else max_distance
        candidates = [
            peak
            for peak in peaks
            if min_distance <= current_peak.price_index - peak.price_index <= max_distance
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda peak: (peak.close_high, peak.rsi_high, peak.price_index))

    def _slope_divergence_metrics(
        self,
        previous_peak: Peak,
        current_peak: Peak,
        params: dict[str, int | float],
    ) -> dict[str, float] | None:
        distance = max(current_peak.close_high_index - previous_peak.close_high_index, 1)
        price_gain_pct = current_peak.close_high / previous_peak.close_high - 1
        if price_gain_pct < float(params["min_price_higher_high"]):
            return None
        rsi_change = current_peak.rsi_high - previous_peak.rsi_high
        price_slope_pct_per_bar = price_gain_pct / distance
        rsi_slope_points_per_bar = rsi_change / distance
        rsi_price_efficiency = rsi_change / max(price_gain_pct * 100, 0.01)
        weak_absolute_rsi = rsi_change <= float(params["max_rsi_rise"])
        weak_relative_rsi = rsi_price_efficiency <= float(params["max_rsi_price_efficiency"])
        if not (weak_absolute_rsi or weak_relative_rsi):
            return None
        return {
            "price_gain_pct": price_gain_pct,
            "rsi_change": rsi_change,
            "price_slope_pct_per_bar": price_slope_pct_per_bar,
            "rsi_slope_points_per_bar": rsi_slope_points_per_bar,
            "rsi_price_efficiency": rsi_price_efficiency,
        }

    def _trend_context(
        self,
        frame: pd.DataFrame,
        peak_index: int,
        params: dict[str, int | float],
    ) -> tuple[int, float, float] | None:
        lookback = int(params["trend_lookback"])
        if peak_index < lookback:
            return None
        window = frame.iloc[peak_index - lookback : peak_index + 1]
        trend_start_label = window["low"].idxmin()
        trend_start = frame.index.get_loc(trend_start_label)
        base_low = float(frame["low"].iloc[trend_start])
        if base_low <= 0:
            return None
        trend_return = float(frame["high"].iloc[peak_index] / base_low - 1)
        if trend_return < float(params["min_trend_return"]):
            return None

        ema_now = frame["ema_fast"].iloc[peak_index]
        ema_then = frame["ema_fast"].iloc[max(0, peak_index - int(params["ema_slope_bars"]))]
        if pd.isna(ema_now) or pd.isna(ema_then) or ema_now <= ema_then:
            return None

        recent_volume = frame["volume"].iloc[max(trend_start, peak_index - 12) : peak_index + 1].mean()
        prior_volume = frame["volume"].iloc[max(0, trend_start - 24) : max(1, trend_start)].mean()
        volume_ma = frame["volume_ma"].iloc[peak_index]
        volume_ratio = float(recent_volume / prior_volume) if prior_volume and not pd.isna(prior_volume) else 1.0
        peak_volume_ok = not pd.isna(volume_ma) and frame["volume"].iloc[peak_index] >= volume_ma * float(
            params["peak_volume_multiplier"]
        )
        sustained_volume_ok = volume_ratio >= float(params["trend_volume_multiplier"])
        if not peak_volume_ok and not sustained_volume_ok:
            return None
        return trend_start, trend_return, volume_ratio

    def _limit_short_plan(
        self,
        frame: pd.DataFrame,
        previous_peak: Peak,
        current_peak: Peak,
        params: dict[str, int | float],
    ) -> dict[str, float | bool] | None:
        current_close = float(frame["close"].iloc[-1])
        atr_value = frame["atr"].iloc[current_peak.price_index]
        if pd.isna(atr_value):
            return None
        atr_float = float(atr_value)
        pullback_depth = max(current_peak.price_high - current_close, 0)
        entry_limit = current_close + pullback_depth * float(params["entry_retrace"])
        min_entry = current_peak.price_high - atr_float * 0.8
        max_entry = current_peak.price_high - atr_float * 0.15
        entry_limit = min(max(entry_limit, min_entry), max_entry)
        if entry_limit <= current_close:
            entry_limit = min(current_peak.price_high * 0.995, current_close + atr_float * 0.25)

        structure_stop = current_peak.price_high + atr_float * float(params["stop_atr_buffer"])
        max_price_risk = float(params["max_margin_loss"]) / max(float(params["leverage_assumption"]), 1)
        capped_stop = entry_limit * (1 + max_price_risk)
        stop_loss = min(structure_stop, capped_stop)
        if stop_loss <= entry_limit:
            return None
        risk = stop_loss - entry_limit
        target_r = float(params["target_reward_r"])
        take_profit_1 = entry_limit - risk * target_r
        take_profit_2 = entry_limit - risk * (target_r + 1)
        take_profit_3 = entry_limit - risk * (target_r + 2)
        floor = entry_limit * 0.25
        take_profit_1 = max(take_profit_1, floor)
        take_profit_2 = max(take_profit_2, floor)
        take_profit_3 = max(take_profit_3, floor)
        return {
            "entry_aggressive": current_close,
            "entry_limit": entry_limit,
            "stop_loss": stop_loss,
            "take_profit_1": take_profit_1,
            "take_profit_2": take_profit_2,
            "take_profit_3": take_profit_3,
            "risk_per_unit": risk,
            "reward_r_1": (entry_limit - take_profit_1) / risk,
            "reward_r_2": (entry_limit - take_profit_2) / risk,
            "reward_r_3": (entry_limit - take_profit_3) / risk,
            "stop_capped": structure_stop > capped_stop,
        }

    def _is_in_cooldown(
        self,
        context: StrategyContext,
        frame: pd.DataFrame,
        setup_id: str,
        cooldown_bars: int,
    ) -> bool:
        key = (context.symbol, context.timeframe, setup_id)
        last_signal_time = self._last_signal_time.get(key)
        if last_signal_time is None or last_signal_time not in frame.index:
            return False
        bars_since = len(frame) - 1 - frame.index.get_loc(last_signal_time)
        return bool(bars_since <= cooldown_bars)


class RsiBullishAccumulationStrategy(Strategy):
    def __init__(self, **parameters: object) -> None:
        super().__init__(name="rsi_bullish_accumulation", parameters=parameters)

    def evaluate(self, context: StrategyContext) -> list[Signal]:
        frame = context.frame.copy()
        lookback = int(self.parameters.get("lookback", 100))
        max_rsi = float(self.parameters.get("max_rsi", 45))
        if len(frame) < lookback:
            return []

        frame["rsi"] = rsi(frame["close"], int(self.parameters.get("rsi_period", 14)))
        swings = _latest_two_swings(frame["low"], "low", lookback)
        if len(swings) < 2:
            return []

        previous, current = swings
        price_lower_low = frame["low"].iloc[current] < frame["low"].iloc[previous]
        rsi_higher_low = frame["rsi"].iloc[current] > frame["rsi"].iloc[previous]
        latest_bar_confirmed = current >= len(frame) - 5
        volume_expands = frame["volume"].tail(20).mean() > frame["volume"].tail(80).mean()
        if price_lower_low and rsi_higher_low and frame["rsi"].iloc[current] <= max_rsi and latest_bar_confirmed:
            return [
                Signal(
                    strategy=self.name,
                    symbol=context.symbol,
                    timeframe=context.timeframe,
                    side=SignalSide.WATCH,
                    reason="RSI bullish divergence; possible accumulation watch",
                    confidence=0.62 if volume_expands else 0.52,
                    price=float(frame["close"].iloc[-1]),
                    timestamp=frame.index[-1].to_pydatetime(),
                    metadata={"volume_expands": bool(volume_expands)},
                )
            ]
        return []
