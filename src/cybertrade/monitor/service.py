from __future__ import annotations

import asyncio
from collections.abc import Iterable

from cybertrade.data.base import MarketDataProvider
from cybertrade.notifications.base import Notifier
from cybertrade.strategies.base import Strategy
from cybertrade.types import MarketSubscription, StrategyContext


class MonitorService:
    def __init__(
        self,
        data_provider: MarketDataProvider,
        strategies: Iterable[Strategy],
        notifiers: Iterable[Notifier],
        max_concurrency: int = 20,
    ) -> None:
        self.data_provider = data_provider
        self.strategies = list(strategies)
        self.notifiers = list(notifiers)
        self.semaphore = asyncio.Semaphore(max_concurrency)

    async def scan_once(self, subscriptions: Iterable[MarketSubscription]) -> int:
        tasks = [self._scan_subscription(subscription) for subscription in subscriptions]
        results = await asyncio.gather(*tasks)
        return sum(results)

    async def _scan_subscription(self, subscription: MarketSubscription) -> int:
        async with self.semaphore:
            frame = await self.data_provider.fetch_ohlcv(
                subscription.symbol,
                subscription.timeframe,
                subscription.limit,
            )
        context = StrategyContext(
            symbol=subscription.symbol,
            timeframe=subscription.timeframe,
            frame=frame,
        )
        signal_count = 0
        for strategy in self.strategies:
            signals = strategy.evaluate(context)
            signal_count += len(signals)
            for signal in signals:
                await asyncio.gather(*(notifier.notify(signal) for notifier in self.notifiers))
        return signal_count
