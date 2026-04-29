from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path

import httpx
import typer
from rich.console import Console
from rich.table import Table

from cybertrade.backtest import BacktestEngine, MultiTimeframeBacktestEngine
from cybertrade.config import get_settings
from cybertrade.data import BinanceFuturesProvider, CsvMarketDataProvider
from cybertrade.monitor import MonitorService
from cybertrade.notifications import ConsoleNotifier, TelegramNotifier, WebhookNotifier
from cybertrade.research import list_event_definitions, run_event_study
from cybertrade.strategies import build_strategy, list_strategies
from cybertrade.types import MarketSubscription, Signal, Trade

app = typer.Typer(help="CyberTrade crypto futures research toolkit.")
console = Console()


def _coerce_strategy_param(value: str) -> object:
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value


def _parse_strategy_params(items: list[str] | None) -> dict[str, object]:
    params: dict[str, object] = {}
    for item in items or []:
        if "=" not in item:
            raise typer.BadParameter("--strategy-param must use key=value format.")
        key, value = item.split("=", 1)
        if not key:
            raise typer.BadParameter("--strategy-param key cannot be empty.")
        params[key] = _coerce_strategy_param(value)
    return params


def _parse_key_value_params(items: list[str] | None) -> dict[str, object]:
    return _parse_strategy_params(items)


def _parse_horizons(value: str) -> list[int]:
    horizons: list[int] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        horizon = int(item)
        if horizon <= 0:
            raise typer.BadParameter("--horizons values must be positive integers.")
        horizons.append(horizon)
    if not horizons:
        raise typer.BadParameter("--horizons must contain at least one positive integer.")
    return horizons


def _default_execution_timeframe(timeframe: str) -> str:
    mapping = {"1h": "15m", "4h": "1h", "1d": "4h"}
    return mapping.get(timeframe, timeframe)


def _build_notifiers() -> list[ConsoleNotifier | TelegramNotifier | WebhookNotifier]:
    settings = get_settings()
    notifiers: list[ConsoleNotifier | TelegramNotifier | WebhookNotifier] = [ConsoleNotifier()]
    if settings.webhook_url:
        notifiers.append(WebhookNotifier(str(settings.webhook_url)))
    if settings.telegram_bot_token and settings.telegram_chat_id:
        notifiers.append(
            TelegramNotifier(
                bot_token=settings.telegram_bot_token,
                chat_id=settings.telegram_chat_id,
            )
        )
    return notifiers


def _print_signal_and_trade_tables(
    signals: list[Signal],
    trades: list[Trade],
    show_signals: int,
    initial_cash: float,
) -> None:
    if show_signals and signals:
        signal_table = Table(title=f"Latest {min(show_signals, len(signals))} Signals")
        signal_table.add_column("Time")
        signal_table.add_column("Side")
        signal_table.add_column("Kind")
        signal_table.add_column("Price")
        signal_table.add_column("Peak High")
        signal_table.add_column("Confidence")
        signal_table.add_column("Reason")
        for signal in signals[-show_signals:]:
            peak_high = signal.metadata.get("current_peak_high", "")
            kind = signal.metadata.get("divergence_kind", signal.metadata.get("execution_trigger", ""))
            signal_table.add_row(
                f"{signal.timestamp:%Y-%m-%d %H:%M}",
                signal.side.value,
                str(kind),
                f"{signal.price:.8g}",
                f"{peak_high:.8g}" if isinstance(peak_high, (int, float)) else str(peak_high),
                f"{signal.confidence:.2f}",
                signal.reason,
            )
        console.print(signal_table)
        planned_signals = [signal for signal in signals[-show_signals:] if "entry_limit" in signal.metadata]
        if planned_signals:
            plan_table = Table(title="Trade Plans")
            plan_table.add_column("Time")
            plan_table.add_column("Entry")
            plan_table.add_column("Aggressive")
            plan_table.add_column("SL")
            plan_table.add_column("TP1")
            plan_table.add_column("TP2")
            plan_table.add_column("TP3")
            plan_table.add_column("R@TP2")
            for signal in planned_signals:
                plan_table.add_row(
                    f"{signal.timestamp:%Y-%m-%d %H:%M}",
                    f"{signal.metadata['entry_limit']:.8g}",
                    f"{signal.metadata['entry_aggressive']:.8g}",
                    f"{signal.metadata['stop_loss']:.8g}",
                    f"{signal.metadata['take_profit_1']:.8g}",
                    f"{signal.metadata['take_profit_2']:.8g}",
                    f"{signal.metadata['take_profit_3']:.8g}",
                    f"{signal.metadata['reward_r_2']:.2f}",
                )
            console.print(plan_table)
    if show_signals and trades:
        trade_table = Table(title=f"Latest {min(show_signals, len(trades))} Trades")
        trade_table.add_column("Entry Time")
        trade_table.add_column("Side")
        trade_table.add_column("Entry")
        trade_table.add_column("Exit Time")
        trade_table.add_column("Exit")
        trade_table.add_column("PnL")
        trade_table.add_column("PnL %")
        trade_table.add_column("Exit Reason")
        for trade in trades[-show_signals:]:
            pnl_pct = trade.pnl / initial_cash
            trade_table.add_row(
                f"{trade.entry_time:%Y-%m-%d %H:%M}",
                trade.side.value,
                f"{trade.entry_price:.8g}",
                f"{trade.exit_time:%Y-%m-%d %H:%M}" if trade.exit_time else "",
                f"{trade.exit_price:.8g}" if trade.exit_price is not None else "",
                f"{trade.pnl:.2f}",
                f"{pnl_pct:.2%}",
                trade.exit_reason,
            )
        console.print(trade_table)


@app.command("list-strategies")
def list_strategy_command() -> None:
    table = Table(title="Available Strategies")
    table.add_column("Name")
    for strategy in list_strategies():
        table.add_row(strategy)
    console.print(table)


@app.command("list-events")
def list_events_command() -> None:
    table = Table(title="Available Research Events")
    table.add_column("Name")
    table.add_column("Description")
    table.add_column("Default Parameters")
    for definition in list_event_definitions():
        params = ", ".join(f"{key}={value}" for key, value in definition.parameters.items())
        table.add_row(definition.name, definition.description, params)
    console.print(table)


@app.command("event-study")
def event_study(
    event: str = typer.Option(..., help="Research event name. Use list-events to inspect options."),
    data: Path | None = typer.Option(None, exists=True, readable=True, help="Optional CSV file."),
    symbol: str = typer.Option("BTCUSDT", help="Trading symbol."),
    timeframe: str = typer.Option("1h", help="Timeframe label."),
    start: datetime | None = typer.Option(None, help="Start time, for example 2025-01-01."),
    end: datetime | None = typer.Option(None, help="End time, for example 2025-06-01."),
    horizons: str = typer.Option("4,12,24,48", help="Forward horizons in bars, comma-separated."),
    limit: int = typer.Option(1_000_000, min=100, help="CSV bars to load when --data is used."),
    event_param: list[str] | None = typer.Option(
        None,
        "--event-param",
        help="Override event parameter, for example --event-param min_zscore=2.5.",
    ),
) -> None:
    async def _run() -> None:
        if data:
            provider = CsvMarketDataProvider(data)
            frame = await provider.fetch_ohlcv(symbol, timeframe, limit=limit)
            if start and end:
                frame = frame.loc[(frame.index >= start) & (frame.index <= end)]
        else:
            if start is None or end is None:
                raise typer.BadParameter("When --data is not provided, both --start and --end are required.")
            provider = BinanceFuturesProvider(get_settings())
            try:
                frame = await provider.fetch_ohlcv_range(symbol, timeframe, start, end)
            except ImportError as exc:
                raise typer.BadParameter(
                    "Your environment uses a SOCKS proxy, but SOCKS support is not installed. "
                    "Run: python3 -m pip install -e '.[dev]'"
                ) from exc
            except httpx.HTTPError as exc:
                raise typer.BadParameter(
                    f"Failed to fetch Binance Futures data: {exc}. "
                    "Check your network, proxy, or CYBERTRADE_BINANCE_BASE_URL."
                ) from exc

        if frame.empty:
            raise typer.BadParameter("No OHLCV data found for this symbol/timeframe/date range.")

        parsed_horizons = _parse_horizons(horizons)
        events, summaries = run_event_study(
            frame,
            event,
            parsed_horizons,
            **_parse_key_value_params(event_param),
        )

        table = Table(title=f"Event Study {symbol} {timeframe} {event}")
        table.add_column("Horizon")
        table.add_column("Samples")
        table.add_column("Win Rate")
        table.add_column("Mean")
        table.add_column("Median")
        table.add_column("Mean Max Up")
        table.add_column("Mean Max Down")
        table.add_column("Payoff")
        for summary in summaries:
            table.add_row(
                str(summary.horizon),
                str(summary.samples),
                f"{summary.win_rate:.2%}",
                f"{summary.mean_return:.2%}",
                f"{summary.median_return:.2%}",
                f"{summary.mean_max_up:.2%}",
                f"{summary.mean_max_down:.2%}",
                f"{summary.payoff_ratio:.2f}",
            )
        console.print(table)

        meta_table = Table(title="Study Metadata")
        meta_table.add_column("Metric")
        meta_table.add_column("Value")
        meta_table.add_row("Events", str(len(events)))
        meta_table.add_row("Bars", str(len(frame)))
        meta_table.add_row("From", str(frame.index[0]))
        meta_table.add_row("To", str(frame.index[-1]))
        meta_table.add_row("Params", str(_parse_key_value_params(event_param)))
        console.print(meta_table)

    asyncio.run(_run())


@app.command()
def backtest(
    data: Path | None = typer.Option(None, exists=True, readable=True, help="Optional CSV file."),
    strategy: str = typer.Option(..., help="Strategy name."),
    symbol: str = typer.Option("BTCUSDT", help="Trading symbol."),
    timeframe: str = typer.Option("1h", help="Timeframe label."),
    start: datetime | None = typer.Option(None, help="Start time, for example 2025-01-01."),
    end: datetime | None = typer.Option(None, help="End time, for example 2025-06-01."),
    initial_cash: float = typer.Option(10_000, min=1),
    warmup_bars: int = typer.Option(120, min=1, help="Bars loaded before strategy evaluation starts."),
    show_signals: int = typer.Option(10, min=0, max=100, help="Number of latest signals to print."),
    leverage: float = typer.Option(1.0, min=1.0, help="Futures leverage used for planned-order backtests."),
    position_fraction: float = typer.Option(1.0, min=0.01, max=1.0, help="Fraction of equity used as margin."),
    entry_mode: str = typer.Option("limit", help="Order entry mode: limit or aggressive."),
    limit_order_bars: int = typer.Option(3, min=1, help="Bars before an unfilled limit entry expires."),
    target_number: int = typer.Option(1, min=1, max=3, help="Take-profit number used for planned trade exits."),
    strategy_param: list[str] | None = typer.Option(
        None,
        "--strategy-param",
        help="Override strategy parameter, for example --strategy-param min_new_high_pct=0.01.",
    ),
) -> None:
    async def _run() -> None:
        if data:
            provider = CsvMarketDataProvider(data)
            frame = await provider.fetch_ohlcv(symbol, timeframe, limit=1_000_000)
            if start and end:
                frame = frame.loc[(frame.index >= start) & (frame.index <= end)]
        else:
            if start is None or end is None:
                raise typer.BadParameter("When --data is not provided, both --start and --end are required.")
            provider = BinanceFuturesProvider(get_settings())
            try:
                frame = await provider.fetch_ohlcv_range(symbol, timeframe, start, end)
            except ImportError as exc:
                raise typer.BadParameter(
                    "Your environment uses a SOCKS proxy, but SOCKS support is not installed. "
                    "Run: python3 -m pip install -e '.[dev]'"
                ) from exc
            except httpx.HTTPError as exc:
                raise typer.BadParameter(
                    f"Failed to fetch Binance Futures data: {exc}. "
                    "Check your network, proxy, or CYBERTRADE_BINANCE_BASE_URL."
                ) from exc

        if frame.empty:
            raise typer.BadParameter("No OHLCV data found for this symbol/timeframe/date range.")

        engine = BacktestEngine(
            strategy=build_strategy(strategy, **_parse_strategy_params(strategy_param)),
            symbol=symbol,
            timeframe=timeframe,
            initial_cash=initial_cash,
            warmup_bars=warmup_bars,
            leverage=leverage,
            position_fraction=position_fraction,
            entry_mode=entry_mode,
            limit_order_bars=limit_order_bars,
            target_number=target_number,
        )
        result = engine.run(frame)
        table = Table(title=f"Backtest {symbol} {timeframe} {strategy}")
        table.add_column("Metric")
        table.add_column("Value")
        table.add_row("Total Return", f"{result.total_return:.2%}")
        table.add_row("Max Drawdown", f"{result.max_drawdown:.2%}")
        table.add_row("Win Rate", f"{result.win_rate:.2%}")
        table.add_row("Trades", str(len(result.trades)))
        table.add_row("Signals", str(len(result.signals)))
        table.add_row("Leverage", f"{leverage:g}x")
        table.add_row("Entry Mode", entry_mode)
        table.add_row("Target", f"TP{target_number}")
        table.add_row("Bars", str(len(frame)))
        table.add_row("Warmup Bars", str(warmup_bars))
        table.add_row("From", str(frame.index[0]))
        table.add_row("To", str(frame.index[-1]))
        console.print(table)
        if show_signals and result.signals:
            signal_table = Table(title=f"Latest {min(show_signals, len(result.signals))} Signals")
            signal_table.add_column("Time")
            signal_table.add_column("Side")
            signal_table.add_column("Kind")
            signal_table.add_column("Price")
            signal_table.add_column("Peak High")
            signal_table.add_column("Confidence")
            signal_table.add_column("Reason")
            for signal in result.signals[-show_signals:]:
                peak_high = signal.metadata.get("current_peak_high", "")
                kind = signal.metadata.get("divergence_kind", "")
                signal_table.add_row(
                    f"{signal.timestamp:%Y-%m-%d %H:%M}",
                    signal.side.value,
                    str(kind),
                    f"{signal.price:.8g}",
                    f"{peak_high:.8g}" if isinstance(peak_high, (int, float)) else str(peak_high),
                    f"{signal.confidence:.2f}",
                    signal.reason,
                )
            console.print(signal_table)
            planned_signals = [
                signal for signal in result.signals[-show_signals:] if "entry_limit" in signal.metadata
            ]
            if planned_signals:
                plan_table = Table(title="Trade Plans")
                plan_table.add_column("Time")
                plan_table.add_column("Entry")
                plan_table.add_column("Aggressive")
                plan_table.add_column("SL")
                plan_table.add_column("TP1")
                plan_table.add_column("TP2")
                plan_table.add_column("TP3")
                plan_table.add_column("R@TP2")
                for signal in planned_signals:
                    plan_table.add_row(
                        f"{signal.timestamp:%Y-%m-%d %H:%M}",
                        f"{signal.metadata['entry_limit']:.8g}",
                        f"{signal.metadata['entry_aggressive']:.8g}",
                        f"{signal.metadata['stop_loss']:.8g}",
                        f"{signal.metadata['take_profit_1']:.8g}",
                        f"{signal.metadata['take_profit_2']:.8g}",
                        f"{signal.metadata['take_profit_3']:.8g}",
                        f"{signal.metadata['reward_r_2']:.2f}",
                    )
                console.print(plan_table)
        if show_signals and result.trades:
            trade_table = Table(title=f"Latest {min(show_signals, len(result.trades))} Trades")
            trade_table.add_column("Entry Time")
            trade_table.add_column("Side")
            trade_table.add_column("Entry")
            trade_table.add_column("Exit Time")
            trade_table.add_column("Exit")
            trade_table.add_column("PnL")
            trade_table.add_column("PnL %")
            trade_table.add_column("Exit Reason")
            for trade in result.trades[-show_signals:]:
                pnl_pct = trade.pnl / initial_cash
                trade_table.add_row(
                    f"{trade.entry_time:%Y-%m-%d %H:%M}",
                    trade.side.value,
                    f"{trade.entry_price:.8g}",
                    f"{trade.exit_time:%Y-%m-%d %H:%M}" if trade.exit_time else "",
                    f"{trade.exit_price:.8g}" if trade.exit_price is not None else "",
                    f"{trade.pnl:.2f}",
                    f"{pnl_pct:.2%}",
                    trade.exit_reason,
                )
            console.print(trade_table)

    asyncio.run(_run())


@app.command("backtest-mtf")
def backtest_mtf(
    strategy: str = typer.Option("rsi_bearish_divergence", help="Setup strategy name."),
    symbol: str = typer.Option("BTCUSDT", help="Trading symbol."),
    timeframe: str = typer.Option("1h", help="Setup timeframe, for example 1h/4h/1d."),
    execution_timeframe: str | None = typer.Option(
        None,
        help="Execution timeframe. Defaults: 1h->15m, 4h->1h, 1d->4h.",
    ),
    start: datetime = typer.Option(..., help="Start time, for example 2026-04-01."),
    end: datetime = typer.Option(..., help="End time, for example 2026-04-28."),
    initial_cash: float = typer.Option(10_000, min=1),
    warmup_bars: int = typer.Option(80, min=1, help="Setup timeframe warmup bars."),
    execution_warmup_bars: int = typer.Option(80, min=30, help="Execution timeframe warmup bars."),
    show_signals: int = typer.Option(20, min=0, max=100),
    leverage: float = typer.Option(1.0, min=1.0),
    position_fraction: float = typer.Option(1.0, min=0.01, max=1.0),
    entry_mode: str = typer.Option("aggressive", help="Order entry mode: limit or aggressive."),
    limit_order_bars: int = typer.Option(3, min=1),
    target_number: int = typer.Option(1, min=1, max=3),
    setup_ttl_bars: int = typer.Option(16, min=1, help="How many setup bars a top setup remains tradable."),
    strategy_param: list[str] | None = typer.Option(None, "--strategy-param"),
) -> None:
    async def _run() -> None:
        provider = BinanceFuturesProvider(get_settings())
        exec_tf = execution_timeframe or _default_execution_timeframe(timeframe)
        try:
            setup_frame, execution_frame = await asyncio.gather(
                provider.fetch_ohlcv_range(symbol, timeframe, start, end),
                provider.fetch_ohlcv_range(symbol, exec_tf, start, end),
            )
        except ImportError as exc:
            raise typer.BadParameter(
                "Your environment uses a SOCKS proxy, but SOCKS support is not installed. "
                "Run: python3 -m pip install -e '.[dev]'"
            ) from exc
        except httpx.HTTPError as exc:
            raise typer.BadParameter(
                f"Failed to fetch Binance Futures data: {exc}. "
                "Check your network, proxy, symbol, or CYBERTRADE_BINANCE_BASE_URL."
            ) from exc
        if setup_frame.empty or execution_frame.empty:
            raise typer.BadParameter("No OHLCV data found for this symbol/timeframe/date range.")

        engine = MultiTimeframeBacktestEngine(
            strategy=build_strategy(strategy, **_parse_strategy_params(strategy_param)),
            symbol=symbol,
            setup_timeframe=timeframe,
            execution_timeframe=exec_tf,
            initial_cash=initial_cash,
            warmup_bars=warmup_bars,
            execution_warmup_bars=execution_warmup_bars,
            leverage=leverage,
            position_fraction=position_fraction,
            entry_mode=entry_mode,
            limit_order_bars=limit_order_bars,
            target_number=target_number,
            setup_ttl_bars=setup_ttl_bars,
        )
        result = engine.run_multi(setup_frame, execution_frame)
        table = Table(title=f"MTF Backtest {symbol} {timeframe}->{exec_tf} {strategy}")
        table.add_column("Metric")
        table.add_column("Value")
        table.add_row("Total Return", f"{result.total_return:.2%}")
        table.add_row("Max Drawdown", f"{result.max_drawdown:.2%}")
        table.add_row("Win Rate", f"{result.win_rate:.2%}")
        table.add_row("Trades", str(len(result.trades)))
        table.add_row("Signals", str(len(result.signals)))
        table.add_row("Leverage", f"{leverage:g}x")
        table.add_row("Entry Mode", entry_mode)
        table.add_row("Target", f"TP{target_number}")
        table.add_row("Setup Bars", str(len(setup_frame)))
        table.add_row("Execution Bars", str(len(execution_frame)))
        table.add_row("From", str(execution_frame.index[0]))
        table.add_row("To", str(execution_frame.index[-1]))
        console.print(table)
        _print_signal_and_trade_tables(result.signals, result.trades, show_signals, initial_cash)

    asyncio.run(_run())


@app.command()
def monitor(
    symbols: str = typer.Option("BTCUSDT,ETHUSDT", help="Comma-separated symbols."),
    timeframes: str = typer.Option("15m,1h", help="Comma-separated timeframes."),
    strategies: str = typer.Option("rsi_bearish_divergence,ma_pullback_long"),
    limit: int = typer.Option(300, min=100, max=1500),
) -> None:
    async def _run() -> None:
        settings = get_settings()
        strategy_instances = [build_strategy(name.strip()) for name in strategies.split(",") if name.strip()]
        service = MonitorService(
            data_provider=BinanceFuturesProvider(settings),
            strategies=strategy_instances,
            notifiers=_build_notifiers(),
            max_concurrency=settings.max_concurrency,
        )
        subscriptions = [
            MarketSubscription(symbol=symbol.strip(), timeframe=timeframe.strip(), limit=limit)
            for symbol in symbols.split(",")
            for timeframe in timeframes.split(",")
            if symbol.strip() and timeframe.strip()
        ]
        count = await service.scan_once(subscriptions)
        console.print(f"Scan complete. Signals: {count}")

    asyncio.run(_run())


@app.command("monitor-all")
def monitor_all(
    timeframes: str = typer.Option("15m,1h"),
    strategies: str = typer.Option("rsi_bearish_divergence,ma_pullback_long,oi_anomaly"),
    limit: int = typer.Option(300, min=100, max=1500),
) -> None:
    async def _run() -> None:
        settings = get_settings()
        provider = BinanceFuturesProvider(settings)
        symbols = await provider.fetch_symbols(settings.quote_asset)
        strategy_instances = [build_strategy(name.strip()) for name in strategies.split(",") if name.strip()]
        service = MonitorService(provider, strategy_instances, _build_notifiers(), settings.max_concurrency)
        subscriptions = [
            MarketSubscription(symbol=symbol, timeframe=timeframe.strip(), limit=limit)
            for symbol in symbols
            for timeframe in timeframes.split(",")
            if timeframe.strip()
        ]
        console.print(f"Scanning {len(subscriptions)} symbol/timeframe subscriptions...")
        count = await service.scan_once(subscriptions)
        console.print(f"Scan complete. Signals: {count}")

    asyncio.run(_run())
