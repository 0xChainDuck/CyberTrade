from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from cybertrade.indicators import moving_average, rsi
from cybertrade.strategies.base import Strategy
from cybertrade.types import BacktestResult, Signal, SignalSide, StrategyContext, Trade


@dataclass(frozen=True)
class PendingPlannedOrder:
    signal: Signal
    entry_price: float
    stop_loss: float
    take_profit: float
    created_index: int
    expires_at_index: int


@dataclass(frozen=True)
class ActiveTopSetup:
    signal: Signal
    created_at: pd.Timestamp
    expires_at: pd.Timestamp


class BacktestEngine:
    def __init__(
        self,
        strategy: Strategy,
        symbol: str,
        timeframe: str,
        initial_cash: float = 10_000,
        fee_rate: float = 0.0004,
        warmup_bars: int = 120,
        leverage: float = 1.0,
        position_fraction: float = 1.0,
        entry_mode: str = "limit",
        limit_order_bars: int = 3,
        target_number: int = 1,
    ) -> None:
        self.strategy = strategy
        self.symbol = symbol
        self.timeframe = timeframe
        self.initial_cash = initial_cash
        self.fee_rate = fee_rate
        self.warmup_bars = warmup_bars
        self.leverage = leverage
        self.position_fraction = position_fraction
        self.entry_mode = entry_mode
        self.limit_order_bars = limit_order_bars
        self.target_number = target_number

    def run(self, frame: pd.DataFrame) -> BacktestResult:
        frame = frame.sort_index()
        equity = self.initial_cash
        peak = equity
        max_drawdown = 0.0
        open_trade: Trade | None = None
        pending_order: PendingPlannedOrder | None = None
        trades: list[Trade] = []
        signals: list[Signal] = []

        for end in range(self.warmup_bars, len(frame) + 1):
            current = frame.iloc[:end]
            bar = current.iloc[-1]
            close = float(current["close"].iloc[-1])
            high = float(bar["high"])
            low = float(bar["low"])
            timestamp = current.index[-1].to_pydatetime()
            current_index = end - 1

            if pending_order is not None and open_trade is None:
                if current_index > pending_order.expires_at_index:
                    pending_order = None
                elif current_index > pending_order.created_index:
                    if low <= pending_order.entry_price <= high:
                        open_trade = self._open_trade(
                            signal=pending_order.signal,
                            entry_price=pending_order.entry_price,
                            timestamp=timestamp,
                            equity=equity,
                            metadata={
                                "entry_mode": "limit",
                                "stop_loss": pending_order.stop_loss,
                                "take_profit": pending_order.take_profit,
                            },
                        )
                        pending_order = None

            if open_trade is not None and open_trade.entry_time < timestamp:
                exit_price, exit_reason = self._planned_exit(open_trade, high=high, low=low)
                if exit_price is not None:
                    open_trade.exit_time = timestamp
                    open_trade.exit_price = exit_price
                    open_trade.exit_reason = exit_reason
                    open_trade.fees += abs(open_trade.size * exit_price) * self.fee_rate
                    equity += open_trade.pnl
                    trades.append(open_trade)
                    open_trade = None

            context = StrategyContext(symbol=self.symbol, timeframe=self.timeframe, frame=current)
            bar_signals = self.strategy.evaluate(context)
            signals.extend(bar_signals)

            for signal in bar_signals:
                if signal.side in {SignalSide.LONG, SignalSide.SHORT} and open_trade is None:
                    if self.entry_mode == "limit" and "entry_limit" in signal.metadata:
                        pending_order = self._planned_order(
                            signal=signal,
                            created_index=current_index,
                        )
                    else:
                        entry_price = float(signal.metadata.get("entry_aggressive", close))
                        open_trade = self._open_trade(
                            signal=signal,
                            entry_price=entry_price,
                            timestamp=timestamp,
                            equity=equity,
                            metadata={
                                "entry_mode": "aggressive",
                                "stop_loss": signal.metadata.get("stop_loss"),
                                "take_profit": self._target_price(signal),
                            },
                        )
                elif signal.side == SignalSide.EXIT and open_trade is not None:
                    open_trade.exit_time = timestamp
                    open_trade.exit_price = close
                    open_trade.exit_reason = signal.reason
                    open_trade.fees += abs(open_trade.size * close) * self.fee_rate
                    equity += open_trade.pnl
                    trades.append(open_trade)
                    open_trade = None

            if open_trade is not None:
                direction = 1 if open_trade.side == SignalSide.LONG else -1
                unrealized = (close - open_trade.entry_price) * direction * open_trade.size
                mark_equity = equity + unrealized
            else:
                mark_equity = equity
            peak = max(peak, mark_equity)
            drawdown = (peak - mark_equity) / peak if peak else 0
            max_drawdown = max(max_drawdown, drawdown)

        if open_trade is not None:
            final_close = float(frame["close"].iloc[-1])
            open_trade.exit_time = frame.index[-1].to_pydatetime()
            open_trade.exit_price = final_close
            open_trade.exit_reason = "final close"
            open_trade.fees += abs(open_trade.size * final_close) * self.fee_rate
            equity += open_trade.pnl
            trades.append(open_trade)

        wins = [trade for trade in trades if trade.pnl > 0]
        return BacktestResult(
            strategy=self.strategy.name,
            symbol=self.symbol,
            timeframe=self.timeframe,
            total_return=(equity - self.initial_cash) / self.initial_cash,
            max_drawdown=max_drawdown,
            win_rate=len(wins) / len(trades) if trades else 0.0,
            trades=trades,
            signals=signals,
        )

    def _planned_order(self, signal: Signal, created_index: int) -> PendingPlannedOrder:
        return PendingPlannedOrder(
            signal=signal,
            entry_price=float(signal.metadata["entry_limit"]),
            stop_loss=float(signal.metadata["stop_loss"]),
            take_profit=self._target_price(signal),
            created_index=created_index,
            expires_at_index=created_index + self.limit_order_bars,
        )

    def _target_price(self, signal: Signal) -> float:
        key = f"take_profit_{self.target_number}"
        if key in signal.metadata:
            return float(signal.metadata[key])
        return float(signal.price)

    def _open_trade(
        self,
        *,
        signal: Signal,
        entry_price: float,
        timestamp: object,
        equity: float,
        metadata: dict[str, object],
    ) -> Trade:
        notional = equity * self.position_fraction * self.leverage
        size = notional / entry_price
        return Trade(
            symbol=self.symbol,
            side=signal.side,
            entry_time=timestamp,
            entry_price=entry_price,
            size=size,
            fees=notional * self.fee_rate,
            reason=signal.reason,
            metadata={**signal.metadata, **metadata, "leverage": self.leverage},
        )

    def _planned_exit(self, trade: Trade, *, high: float, low: float) -> tuple[float | None, str]:
        stop_loss = trade.metadata.get("stop_loss")
        take_profit = trade.metadata.get("take_profit")
        if stop_loss is None or take_profit is None:
            return None, ""
        stop = float(stop_loss)
        target = float(take_profit)
        if trade.side == SignalSide.SHORT:
            if high >= stop:
                return stop, "stop_loss"
            if low <= target:
                return target, f"take_profit_{self.target_number}"
        if trade.side == SignalSide.LONG:
            if low <= stop:
                return stop, "stop_loss"
            if high >= target:
                return target, f"take_profit_{self.target_number}"
        return None, ""


class MultiTimeframeBacktestEngine(BacktestEngine):
    def __init__(
        self,
        strategy: Strategy,
        symbol: str,
        setup_timeframe: str,
        execution_timeframe: str,
        initial_cash: float = 10_000,
        fee_rate: float = 0.0004,
        warmup_bars: int = 120,
        execution_warmup_bars: int = 80,
        leverage: float = 1.0,
        position_fraction: float = 1.0,
        entry_mode: str = "limit",
        limit_order_bars: int = 3,
        target_number: int = 1,
        setup_ttl_bars: int = 16,
    ) -> None:
        super().__init__(
            strategy=strategy,
            symbol=symbol,
            timeframe=setup_timeframe,
            initial_cash=initial_cash,
            fee_rate=fee_rate,
            warmup_bars=warmup_bars,
            leverage=leverage,
            position_fraction=position_fraction,
            entry_mode=entry_mode,
            limit_order_bars=limit_order_bars,
            target_number=target_number,
        )
        self.execution_timeframe = execution_timeframe
        self.execution_warmup_bars = execution_warmup_bars
        self.setup_ttl_bars = setup_ttl_bars

    def run_multi(self, setup_frame: pd.DataFrame, execution_frame: pd.DataFrame) -> BacktestResult:
        setup_frame = setup_frame.sort_index()
        execution_frame = execution_frame.sort_index()
        equity = self.initial_cash
        peak = equity
        max_drawdown = 0.0
        open_trade: Trade | None = None
        pending_order: PendingPlannedOrder | None = None
        active_setup: ActiveTopSetup | None = None
        trades: list[Trade] = []
        signals: list[Signal] = []
        evaluated_setup_times: set[pd.Timestamp] = set()

        for end in range(self.execution_warmup_bars, len(execution_frame) + 1):
            execution_current = execution_frame.iloc[:end]
            bar = execution_current.iloc[-1]
            close = float(bar["close"])
            high = float(bar["high"])
            low = float(bar["low"])
            timestamp = pd.Timestamp(execution_current.index[-1])
            timestamp_dt = timestamp.to_pydatetime()
            current_index = end - 1

            if pending_order is not None and open_trade is None:
                if current_index > pending_order.expires_at_index:
                    pending_order = None
                elif current_index > pending_order.created_index and low <= pending_order.entry_price <= high:
                    open_trade = self._open_trade(
                        signal=pending_order.signal,
                        entry_price=pending_order.entry_price,
                        timestamp=timestamp_dt,
                        equity=equity,
                        metadata={
                            "entry_mode": "limit",
                            "stop_loss": pending_order.stop_loss,
                            "take_profit": pending_order.take_profit,
                        },
                    )
                    pending_order = None

            if open_trade is not None and open_trade.entry_time < timestamp_dt:
                exit_price, exit_reason = self._planned_exit(open_trade, high=high, low=low)
                if exit_price is not None:
                    open_trade.exit_time = timestamp_dt
                    open_trade.exit_price = exit_price
                    open_trade.exit_reason = exit_reason
                    open_trade.fees += abs(open_trade.size * exit_price) * self.fee_rate
                    equity += open_trade.pnl
                    trades.append(open_trade)
                    open_trade = None

            setup_current = setup_frame.loc[setup_frame.index <= timestamp]
            if len(setup_current) >= self.warmup_bars:
                setup_time = pd.Timestamp(setup_current.index[-1])
                if setup_time not in evaluated_setup_times:
                    evaluated_setup_times.add(setup_time)
                    context = StrategyContext(
                        symbol=self.symbol,
                        timeframe=self.timeframe,
                        frame=setup_current,
                    )
                    setup_signals = self.strategy.evaluate(context)
                    signals.extend(setup_signals)
                    for signal in setup_signals:
                        if "top_zone_high" not in signal.metadata:
                            continue
                        ttl_delta = _timeframe_to_timedelta(self.timeframe) * self.setup_ttl_bars
                        active_setup = ActiveTopSetup(
                            signal=signal,
                            created_at=pd.Timestamp(signal.timestamp),
                            expires_at=pd.Timestamp(signal.timestamp) + ttl_delta,
                        )

            if active_setup is not None and timestamp > active_setup.expires_at:
                active_setup = None

            if active_setup is not None and open_trade is None and pending_order is None:
                execution_signal = self._execution_short_signal(
                    setup_signal=active_setup.signal,
                    execution_frame=execution_current,
                    timestamp=timestamp,
                )
                if execution_signal is not None:
                    signals.append(execution_signal)
                    if self.entry_mode == "limit":
                        pending_order = self._planned_order(
                            signal=execution_signal,
                            created_index=current_index,
                        )
                    else:
                        entry_price = float(execution_signal.metadata["entry_aggressive"])
                        open_trade = self._open_trade(
                            signal=execution_signal,
                            entry_price=entry_price,
                            timestamp=timestamp_dt,
                            equity=equity,
                            metadata={
                                "entry_mode": "aggressive",
                                "stop_loss": execution_signal.metadata["stop_loss"],
                                "take_profit": self._target_price(execution_signal),
                            },
                        )
                    active_setup = None

            if open_trade is not None:
                direction = 1 if open_trade.side == SignalSide.LONG else -1
                unrealized = (close - open_trade.entry_price) * direction * open_trade.size
                mark_equity = equity + unrealized
            else:
                mark_equity = equity
            peak = max(peak, mark_equity)
            drawdown = (peak - mark_equity) / peak if peak else 0
            max_drawdown = max(max_drawdown, drawdown)

        if open_trade is not None:
            final_close = float(execution_frame["close"].iloc[-1])
            open_trade.exit_time = execution_frame.index[-1].to_pydatetime()
            open_trade.exit_price = final_close
            open_trade.exit_reason = "final close"
            open_trade.fees += abs(open_trade.size * final_close) * self.fee_rate
            equity += open_trade.pnl
            trades.append(open_trade)

        wins = [trade for trade in trades if trade.pnl > 0]
        return BacktestResult(
            strategy=f"{self.strategy.name}_mtf",
            symbol=self.symbol,
            timeframe=f"{self.timeframe}->{self.execution_timeframe}",
            total_return=(equity - self.initial_cash) / self.initial_cash,
            max_drawdown=max_drawdown,
            win_rate=len(wins) / len(trades) if trades else 0.0,
            trades=trades,
            signals=signals,
        )

    def _execution_short_signal(
        self,
        *,
        setup_signal: Signal,
        execution_frame: pd.DataFrame,
        timestamp: pd.Timestamp,
    ) -> Signal | None:
        if len(execution_frame) < max(30, self.execution_warmup_bars // 2):
            return None
        frame = execution_frame.tail(80).copy()
        frame["rsi"] = rsi(frame["close"], 14)
        frame["volume_ma"] = moving_average(frame["volume"], 20)
        ma = moving_average(frame["close"], 20)
        close = float(frame["close"].iloc[-1])
        high = float(frame["high"].iloc[-1])
        low = float(frame["low"].iloc[-1])
        open_ = float(frame["open"].iloc[-1])
        zone_high = float(setup_signal.metadata["top_zone_high"])
        zone_low = float(setup_signal.metadata["top_zone_low"])
        setup_close = float(setup_signal.price)
        peak_high = float(setup_signal.metadata.get("current_peak_high", zone_high))
        trade_floor = min(zone_low, setup_close, peak_high * 0.9) * 0.97
        if close > zone_high * 1.01 or close < trade_floor:
            return None

        recent = frame.iloc[-10:]
        previous = frame.iloc[-24:-1]
        if previous.empty:
            return None
        prior_low = float(previous["low"].tail(10).min())
        recent_high = float(recent["high"].max())
        previous_close = float(frame["close"].iloc[-2])
        latest_range = high - low
        rejection_ratio = (high - close) / latest_range if latest_range > 0 else 0.0
        body_ratio = abs(close - open_) / open_ if open_ else 0.0
        close_position = (close - low) / latest_range if latest_range > 0 else 0.5
        ma_latest = ma.iloc[-1]
        ma_prev = ma.iloc[-4]
        rsi_latest = float(frame["rsi"].iloc[-1])
        rsi_prev = float(frame["rsi"].iloc[-4]) if not pd.isna(frame["rsi"].iloc[-4]) else rsi_latest
        volume_ma = frame["volume_ma"].iloc[-1]
        volume_ratio = (
            float(frame["volume"].iloc[-1] / volume_ma)
            if not pd.isna(volume_ma) and float(volume_ma) > 0
            else 1.0
        )
        red_pullback = close < open_ and close < previous_close and body_ratio >= 0.001
        weak_upper_rejection = rejection_ratio >= 0.35 and close_position <= 0.65
        momentum_fades = rsi_latest <= rsi_prev or rsi_latest < 58
        micro_break = close < prior_low and rsi_latest < 55
        ma_rollover = not pd.isna(ma_latest) and not pd.isna(ma_prev) and close < ma_latest and ma_latest <= ma_prev
        lower_tf_trigger = (red_pullback or weak_upper_rejection) and momentum_fades
        if not (lower_tf_trigger or micro_break or ma_rollover):
            return None

        max_stop_pct = min(0.045, 0.06 / max(self.leverage, 1))
        structure_stop = max(recent_high, high) * 1.004
        stop_cap = min(close * (1 + max_stop_pct), zone_high * 1.004)
        stop_loss = min(structure_stop, stop_cap)
        if stop_loss <= close:
            return None
        risk = stop_loss - close
        take_profit_1 = close - risk * 3.0
        take_profit_2 = close - risk * 4.0
        take_profit_3 = close - risk * 5.0
        floor = close * 0.25
        take_profit_1 = max(take_profit_1, floor)
        take_profit_2 = max(take_profit_2, floor)
        take_profit_3 = max(take_profit_3, floor)
        entry_limit = min(close + risk * 0.2, recent_high)
        if micro_break:
            trigger = "lower_tf_micro_break"
        elif ma_rollover and not lower_tf_trigger:
            trigger = "lower_tf_ma_rollover"
        elif red_pullback:
            trigger = "lower_tf_red_pullback"
        else:
            trigger = "lower_tf_upper_rejection"
        metadata = {
            **setup_signal.metadata,
            "setup_timeframe": self.timeframe,
            "execution_timeframe": self.execution_timeframe,
            "execution_trigger": trigger,
            "entry_aggressive": close,
            "entry_limit": entry_limit,
            "stop_loss": stop_loss,
            "take_profit_1": take_profit_1,
            "take_profit_2": take_profit_2,
            "take_profit_3": take_profit_3,
            "risk_per_unit": risk,
            "reward_r_1": (close - take_profit_1) / risk,
            "reward_r_2": (close - take_profit_2) / risk,
            "reward_r_3": (close - take_profit_3) / risk,
            "execution_rsi": rsi_latest,
            "execution_rejection_ratio": rejection_ratio,
            "execution_body_ratio": body_ratio,
            "execution_volume_ratio": volume_ratio,
            "execution_prior_low": prior_low,
        }
        confidence_boost = 0.1 if trigger in {"lower_tf_red_pullback", "lower_tf_upper_rejection"} else 0.05
        confidence = min(0.95, setup_signal.confidence + confidence_boost)
        return Signal(
            strategy=f"{self.strategy.name}_mtf",
            symbol=self.symbol,
            timeframe=self.execution_timeframe,
            side=SignalSide.SHORT,
            reason=f"MTF short: {self.timeframe} top setup confirmed by {self.execution_timeframe} {trigger}",
            confidence=confidence,
            price=close,
            timestamp=timestamp.to_pydatetime(),
            metadata=metadata,
        )


def _timeframe_to_timedelta(timeframe: str) -> pd.Timedelta:
    unit = timeframe[-1]
    amount = int(timeframe[:-1])
    if unit == "m":
        return pd.Timedelta(minutes=amount)
    if unit == "h":
        return pd.Timedelta(hours=amount)
    if unit == "d":
        return pd.Timedelta(days=amount)
    if unit == "w":
        return pd.Timedelta(weeks=amount)
    raise ValueError(f"Unsupported timeframe: {timeframe}")
