from __future__ import annotations

from functools import lru_cache

from pydantic import AnyHttpUrl, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="CYBERTRADE_",
        extra="ignore",
    )

    exchange: str = "binance"
    quote_asset: str = "USDT"
    default_timeframes: str = "15m,1h,4h"
    max_concurrency: int = Field(default=20, ge=1, le=200)
    webhook_url: AnyHttpUrl | None = None
    binance_base_url: AnyHttpUrl = "https://fapi.binance.com"
    telegram_bot_token: str | None = None
    telegram_chat_id: str | None = None

    @property
    def timeframe_list(self) -> list[str]:
        return [item.strip() for item in self.default_timeframes.split(",") if item.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
