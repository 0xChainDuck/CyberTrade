from __future__ import annotations

import pandas as pd

from cybertrade.indicators import atr, kdj, macd
from cybertrade.strategies.base import Strategy
from cybertrade.types import Signal, SignalSide, StrategyContext


class MacdKdjResonanceStrategy(Strategy):
    def __init__(self, **parameters: object) -> None:
        super().__init__(name="macd_kdj_resonance", parameters=parameters)

    def evaluate(self, context: StrategyContext) -> list[Signal]:
        frame = context.frame.copy()
        min_bars = int(self.parameters.get("min_bars", 80))
        if len(frame) < min_bars:
            return []

        macd_frame = macd(
            frame["close"],
            fast=int(self.parameters.get("macd_fast", 12)),
            slow=int(self.parameters.get("macd_slow", 26)),
            signal=int(self.parameters.get("macd_signal", 9)),
        )
        kdj_frame = kdj(
            frame,
            period=int(self.parameters.get("kdj_period", 9)),
            k_smoothing=int(self.parameters.get("kdj_k_smoothing", 3)),
            d_smoothing=int(self.parameters.get("kdj_d_smoothing", 3)),
        )
        frame = frame.join(macd_frame).join(kdj_frame)
        frame["atr"] = atr(frame, int(self.parameters.get("atr_period", 14)))
        if frame[["macd_dif", "macd_dea", "macd_hist", "kdj_k", "kdj_d", "kdj_j", "atr"]].tail(3).isna().any().any():
            return []

        latest = frame.iloc[-1]
        previous = frame.iloc[-2]
        close = float(latest["close"])
        zero_band = close * float(self.parameters.get("macd_zero_band_pct", 0.002))
        oversold = float(self.parameters.get("kdj_oversold", 20))
        overbought = float(self.parameters.get("kdj_overbought", 80))
        j_midline = float(self.parameters.get("kdj_midline", 50))
        resonance_window = int(self.parameters.get("resonance_window", 4))

        macd_golden = _crossed_above(previous["macd_dif"], previous["macd_dea"], latest["macd_dif"], latest["macd_dea"])
        macd_dead = _crossed_below(previous["macd_dif"], previous["macd_dea"], latest["macd_dif"], latest["macd_dea"])
        recent_macd_golden = _recent_cross(frame, "macd_dif", "macd_dea", "above", resonance_window)
        recent_macd_dead = _recent_cross(frame, "macd_dif", "macd_dea", "below", resonance_window)
        recent_kdj_golden = _recent_cross(frame, "kdj_k", "kdj_d", "above", resonance_window)
        recent_kdj_dead = _recent_cross(frame, "kdj_k", "kdj_d", "below", resonance_window)
        near_or_above_zero = float(latest["macd_dif"]) >= -zero_band
        near_or_below_zero = float(latest["macd_dif"]) <= zero_band
        kdj_oversold = min(float(latest["kdj_k"]), float(latest["kdj_d"]), float(latest["kdj_j"])) <= oversold
        kdj_overbought = max(float(latest["kdj_k"]), float(latest["kdj_d"]), float(latest["kdj_j"])) >= overbought
        recent_kdj_oversold = _recent_min(frame, "kdj_j", resonance_window) <= oversold
        recent_kdj_overbought = _recent_max(frame, "kdj_j", resonance_window) >= overbought
        bullish_alignment = float(latest["macd_dif"]) > float(latest["macd_dea"]) and float(latest["kdj_k"]) > float(latest["kdj_d"])
        bearish_alignment = float(latest["macd_dif"]) < float(latest["macd_dea"]) and float(latest["kdj_k"]) < float(latest["kdj_d"])
        require_fresh_cross = bool(self.parameters.get("require_fresh_cross", True))
        fresh_bullish_cross = macd_golden or _crossed_above(
            previous["kdj_k"],
            previous["kdj_d"],
            latest["kdj_k"],
            latest["kdj_d"],
        )
        fresh_bearish_cross = macd_dead or _crossed_below(
            previous["kdj_k"],
            previous["kdj_d"],
            latest["kdj_k"],
            latest["kdj_d"],
        )

        if (
            recent_macd_golden
            and near_or_above_zero
            and recent_kdj_golden
            and recent_kdj_oversold
            and bullish_alignment
            and (fresh_bullish_cross or not require_fresh_cross)
        ):
            return [
                self._entry_signal(
                    context=context,
                    frame=frame,
                    side=SignalSide.LONG,
                    reason="MACD and KDJ bullish resonance within recent bars",
                    confidence=0.72,
                )
            ]

        if (
            recent_macd_dead
            and near_or_below_zero
            and recent_kdj_dead
            and recent_kdj_overbought
            and bearish_alignment
            and (fresh_bearish_cross or not require_fresh_cross)
        ):
            return [
                self._entry_signal(
                    context=context,
                    frame=frame,
                    side=SignalSide.SHORT,
                    reason="MACD and KDJ bearish resonance within recent bars",
                    confidence=0.72,
                )
            ]

        emit_watch_signals = bool(self.parameters.get("emit_watch_signals", False))
        emit_exit_signals = bool(self.parameters.get("emit_exit_signals", False))
        hist_expansion_bars = int(self.parameters.get("hist_expansion_bars", 3))
        recent_hist = frame["macd_hist"].tail(hist_expansion_bars)
        if emit_watch_signals and len(recent_hist) == hist_expansion_bars and recent_hist.is_monotonic_increasing and recent_hist.iloc[-1] > 0:
            if float(latest["kdj_j"]) >= j_midline:
                return [self._watch_signal(context, frame, "long_hold", "MACD red histogram expanding with KDJ J above 50")]

        if emit_watch_signals and len(recent_hist) == hist_expansion_bars and recent_hist.is_monotonic_decreasing and recent_hist.iloc[-1] < 0:
            if float(latest["kdj_j"]) <= j_midline:
                return [self._watch_signal(context, frame, "short_hold", "MACD green histogram expanding with KDJ J below 50")]

        neutral_low = float(self.parameters.get("kdj_neutral_low", 40))
        neutral_high = float(self.parameters.get("kdj_neutral_high", 60))
        cross_lookback = int(self.parameters.get("neutral_cross_lookback", 5))
        recent_crosses = _macd_cross_count(frame.tail(cross_lookback + 1))
        if emit_watch_signals and recent_crosses >= 2 and neutral_low <= float(latest["kdj_j"]) <= neutral_high:
            return [self._watch_signal(context, frame, "neutral", "MACD whipsaw near zero with KDJ oscillating between 40 and 60")]

        if emit_exit_signals and (macd_dead or kdj_overbought):
            return [
                self._exit_signal(
                    context,
                    frame,
                    "Protective exit reference: MACD bearish cross or KDJ entered overbought opposite extreme",
                    "exit_long",
                )
            ]
        if emit_exit_signals and (macd_golden or kdj_oversold):
            return [
                self._exit_signal(
                    context,
                    frame,
                    "Protective exit reference: MACD bullish cross or KDJ entered oversold opposite extreme",
                    "exit_short",
                )
            ]

        return []

    def _entry_signal(
        self,
        *,
        context: StrategyContext,
        frame: pd.DataFrame,
        side: SignalSide,
        reason: str,
        confidence: float,
    ) -> Signal:
        latest = frame.iloc[-1]
        stop_lookback = int(self.parameters.get("stop_lookback", 12))
        reward_r = float(self.parameters.get("target_reward_r", 2.0))
        atr_buffer = float(latest["atr"]) * float(self.parameters.get("stop_atr_buffer", 0.2))
        entry = float(latest["close"])
        atr_value = float(latest["atr"])
        pullback_atr = float(self.parameters.get("entry_pullback_atr", 0.15))
        if side == SignalSide.LONG:
            structure_stop = float(frame["low"].tail(stop_lookback).min()) - atr_buffer
            raw_risk = max(entry - structure_stop, entry * 0.001)
            risk = self._bounded_risk(entry=entry, raw_risk=raw_risk, atr_value=atr_value)
            stop_loss = entry - risk
            take_profit = entry + risk * reward_r
            take_profit_2 = entry + risk * (reward_r + 1)
            take_profit_3 = entry + risk * (reward_r + 2)
            entry_limit = entry - atr_value * pullback_atr
        else:
            structure_stop = float(frame["high"].tail(stop_lookback).max()) + atr_buffer
            raw_risk = max(structure_stop - entry, entry * 0.001)
            risk = self._bounded_risk(entry=entry, raw_risk=raw_risk, atr_value=atr_value)
            stop_loss = entry + risk
            take_profit = entry - risk * reward_r
            take_profit_2 = entry - risk * (reward_r + 1)
            take_profit_3 = entry - risk * (reward_r + 2)
            entry_limit = entry + atr_value * pullback_atr

        return Signal(
            strategy=self.name,
            symbol=context.symbol,
            timeframe=context.timeframe,
            side=side,
            reason=reason,
            confidence=confidence,
            price=entry,
            timestamp=frame.index[-1].to_pydatetime(),
            metadata={
                "entry_aggressive": entry,
                "entry_limit": entry_limit,
                "stop_loss": stop_loss,
                "take_profit_1": take_profit,
                "take_profit_2": take_profit_2,
                "take_profit_3": take_profit_3,
                "reward_r_1": reward_r,
                "reward_r_2": reward_r + 1,
                "reward_r_3": reward_r + 2,
                "risk_pct": risk / entry,
                "raw_risk_pct": raw_risk / entry,
                "macd_dif": float(latest["macd_dif"]),
                "macd_dea": float(latest["macd_dea"]),
                "macd_hist": float(latest["macd_hist"]),
                "kdj_k": float(latest["kdj_k"]),
                "kdj_d": float(latest["kdj_d"]),
                "kdj_j": float(latest["kdj_j"]),
            },
        )

    def _bounded_risk(self, *, entry: float, raw_risk: float, atr_value: float) -> float:
        min_stop_pct = float(self.parameters.get("min_stop_pct", 0.008))
        max_stop_pct = float(self.parameters.get("max_stop_pct", 0.035))
        atr_stop_multiple = float(self.parameters.get("atr_stop_multiple", 1.5))
        min_risk = entry * min_stop_pct
        max_risk = entry * max_stop_pct
        atr_risk = atr_value * atr_stop_multiple if atr_value > 0 else max_risk
        return max(min(raw_risk, atr_risk, max_risk), min_risk)

    def _watch_signal(self, context: StrategyContext, frame: pd.DataFrame, phase: str, reason: str) -> Signal:
        latest = frame.iloc[-1]
        return Signal(
            strategy=self.name,
            symbol=context.symbol,
            timeframe=context.timeframe,
            side=SignalSide.WATCH,
            reason=reason,
            confidence=0.55,
            price=float(latest["close"]),
            timestamp=frame.index[-1].to_pydatetime(),
            metadata={
                "phase": phase,
                "macd_hist": float(latest["macd_hist"]),
                "kdj_j": float(latest["kdj_j"]),
            },
        )

    def _exit_signal(self, context: StrategyContext, frame: pd.DataFrame, reason: str, phase: str) -> Signal:
        latest = frame.iloc[-1]
        return Signal(
            strategy=self.name,
            symbol=context.symbol,
            timeframe=context.timeframe,
            side=SignalSide.EXIT,
            reason=reason,
            confidence=0.58,
            price=float(latest["close"]),
            timestamp=frame.index[-1].to_pydatetime(),
            metadata={
                "phase": phase,
                "macd_dif": float(latest["macd_dif"]),
                "macd_dea": float(latest["macd_dea"]),
                "kdj_j": float(latest["kdj_j"]),
            },
        )


def _crossed_above(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    return float(previous_left) <= float(previous_right) and float(left) > float(right)


def _crossed_below(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    return float(previous_left) >= float(previous_right) and float(left) < float(right)


def _macd_cross_count(frame: pd.DataFrame) -> int:
    count = 0
    for index in range(1, len(frame)):
        previous = frame.iloc[index - 1]
        current = frame.iloc[index]
        if _crossed_above(previous["macd_dif"], previous["macd_dea"], current["macd_dif"], current["macd_dea"]):
            count += 1
        elif _crossed_below(previous["macd_dif"], previous["macd_dea"], current["macd_dif"], current["macd_dea"]):
            count += 1
    return count


def _recent_cross(
    frame: pd.DataFrame,
    left_column: str,
    right_column: str,
    direction: str,
    lookback: int,
) -> bool:
    recent = frame.tail(max(lookback, 1) + 1)
    for index in range(1, len(recent)):
        previous = recent.iloc[index - 1]
        current = recent.iloc[index]
        if direction == "above" and _crossed_above(
            previous[left_column],
            previous[right_column],
            current[left_column],
            current[right_column],
        ):
            return True
        if direction == "below" and _crossed_below(
            previous[left_column],
            previous[right_column],
            current[left_column],
            current[right_column],
        ):
            return True
    return False


def _recent_min(frame: pd.DataFrame, column: str, lookback: int) -> float:
    return float(frame[column].tail(max(lookback, 1)).min())


def _recent_max(frame: pd.DataFrame, column: str, lookback: int) -> float:
    return float(frame[column].tail(max(lookback, 1)).max())
