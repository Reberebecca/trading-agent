from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class RiskLimits(BaseSettings):
    model_config = SettingsConfigDict(extra="allow")

    max_position_pct: float = 0.10
    max_single_name_exposure: float = 0.15
    max_sector_exposure: float = 0.40
    max_gross_exposure: float = 1.00
    max_net_exposure: float = 1.00
    max_leverage: float = 1.00
    max_order_notional: float = 500.0
    max_daily_loss: float = 50.0
    max_weekly_loss: float = 150.0
    max_drawdown: float = 0.08
    max_turnover: float = 2.0
    max_orders_per_minute: float = 6.0
    max_repeated_orders: int = 3
    max_spread_bps: float = 20.0
    min_adv_notional: float = 1_000_000.0
    max_data_age_seconds: float = 120.0
    max_forecast_age_seconds: float = 300.0
    max_model_uncertainty: float = 0.80
    max_correlated_exposure: float = 0.50
    earnings_blackout: bool = True
    news_event_blackout: bool = False
    halt_on_broker_disconnect: bool = True
    halt_on_reconcile_fail: bool = True
    halt_on_cash_mismatch: bool = True


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TRADING_AGENT_",
        env_file=str(ROOT / ".env"),
        extra="ignore",
    )

    mode: Literal["backtest", "historical_replay", "shadow", "paper", "live"] = "paper"
    enable_live: bool = False
    account_id: str = "paper-local"
    starting_cash: float = 10_000.0
    database_url: str = f"sqlite:///{ROOT / 'data' / 'trading.db'}"
    universe: list[str] = Field(default_factory=lambda: ["SPY", "QQQ", "IWM", "TLT", "GLD"])
    poll_seconds: int = 60
    lookback_bars: int = 20
    fractional_kelly: float = 0.25
    vol_target: float = 0.10
    slippage_bps: float = 5.0
    spread_bps: float = 4.0
    fee_bps: float = 0.0
    latency_bars: int = 1
    kill_switch_path: Path = ROOT / "data" / "KILL"
    log_level: str = "INFO"
    openai_api_key: str | None = None
    enable_llm_agents: bool = False
    robinhood_mcp_url: str = "https://agent.robinhood.com/mcp/trading"
    risk: RiskLimits = Field(default_factory=RiskLimits)

    def assert_not_accidental_live(self) -> None:
        if self.mode == "live" and not self.enable_live:
            raise RuntimeError(
                "LIVE mode refused: set TRADING_AGENT_ENABLE_LIVE=true and mode=live explicitly"
            )


def load_settings(**overrides: object) -> Settings:
    return Settings(**overrides)


def load_yaml_settings(path: Path | None = None, **overrides: object) -> Settings:
    config_path = path or ROOT / "config" / "settings.yaml"
    data = yaml.safe_load(config_path.read_text()) or {}
    risk = data.pop("risk", {}) or {}
    merged = {**data, **overrides}
    if "risk" not in merged:
        merged["risk"] = RiskLimits(**risk)
    return Settings(**merged)
