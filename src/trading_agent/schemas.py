from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Mode(str, Enum):
    BACKTEST = "backtest"
    HISTORICAL_REPLAY = "historical_replay"
    SHADOW = "shadow"
    PAPER = "paper"
    LIVE = "live"


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"


class SignalDirection(str, Enum):
    LONG = "long"
    SHORT = "short"
    FLAT = "flat"


class OrderStatus(str, Enum):
    NEW = "new"
    RISK_PENDING = "risk_pending"
    RISK_REJECTED = "risk_rejected"
    SUBMITTING = "submitting"
    SUBMITTED = "submitted"
    PARTIAL = "partial"
    FILLED = "filled"
    CANCELED = "canceled"
    REJECTED = "rejected"
    UNKNOWN = "unknown"
    RECONCILING = "reconciling"


class Regime(str, Enum):
    RISK_ON = "risk_on"
    RISK_OFF = "risk_off"
    HIGH_VOL = "high_vol"
    LOW_VOL = "low_vol"
    UNKNOWN = "unknown"


class StrictModel(BaseModel):
    model_config = {"extra": "forbid", "protected_namespaces": ()}


class MarketSnapshot(StrictModel):
    symbol: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    bid: float | None = None
    ask: float | None = None
    vwap: float | None = None
    source: str = "unknown"
    data_freshness_seconds: float = 0.0

    @property
    def spread(self) -> float | None:
        if self.bid is None or self.ask is None:
            return None
        return max(0.0, self.ask - self.bid)

    @property
    def mid(self) -> float:
        if self.bid is not None and self.ask is not None:
            return (self.bid + self.ask) / 2
        return self.close


class FeatureSnapshot(StrictModel):
    symbol: str
    timestamp: datetime
    lookback: int
    zscore: float | None = None
    sma_fast: float | None = None
    sma_slow: float | None = None
    rsi: float | None = None
    realized_vol: float | None = None
    overnight_return: float | None = None
    lookback_return: float | None = None
    volume_ratio: float | None = None
    extras: dict[str, float] = Field(default_factory=dict)


class ResearchEvidence(StrictModel):
    evidence_id: str
    source: str
    timestamp: datetime
    symbol: str | None = None
    summary: str
    sentiment: float | None = None
    untrusted: bool = True
    raw_hash: str | None = None


class AgentSignal(StrictModel):
    agent_id: str
    timestamp: datetime
    symbol: str
    signal: SignalDirection
    horizon_minutes: int = 390
    expected_return: float = 0.0
    expected_volatility: float = 0.0
    confidence: float = Field(ge=0.0, le=1.0)
    data_freshness_seconds: float = 0.0
    regime: Regime = Regime.UNKNOWN
    evidence_ids: list[str] = Field(default_factory=list)
    invalidators: list[str] = Field(default_factory=list)
    model_version: str
    rationale: str = ""

    @field_validator("confidence")
    @classmethod
    def clip_conf(cls, v: float) -> float:
        return min(1.0, max(0.0, v))


class StrategySignal(StrictModel):
    strategy_id: str
    timestamp: datetime
    symbol: str
    signal: SignalDirection
    strength: float
    horizon_minutes: int
    expected_return: float
    expected_volatility: float
    confidence: float
    features: FeatureSnapshot
    disable_reason: str | None = None
    model_version: str


class TradeIntent(StrictModel):
    intent_id: str
    timestamp: datetime
    symbol: str
    side: Side
    notional: float
    quantity: float | None = None
    limit_price: float | None = None
    strategy_id: str
    agent_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    idempotency_key: str
    mode: Mode
    reason: str


class RiskDecision(StrictModel):
    allowed: bool
    reasons: list[str] = Field(default_factory=list)
    intent_id: str
    timestamp: datetime
    caps_applied: dict[str, float] = Field(default_factory=dict)
    resized_notional: float | None = None


class TargetPosition(StrictModel):
    symbol: str
    target_notional: float
    target_qty: float
    current_qty: float = 0.0
    strategy_weights: dict[str, float] = Field(default_factory=dict)


class TargetPortfolio(StrictModel):
    timestamp: datetime
    cash: float
    equity: float
    positions: list[TargetPosition]
    gross_exposure: float
    net_exposure: float
    notes: list[str] = Field(default_factory=list)


class ExecutableOrder(StrictModel):
    order_id: str
    intent_id: str
    idempotency_key: str
    timestamp: datetime
    symbol: str
    side: Side
    quantity: float
    notional: float
    order_type: Literal["market", "limit"] = "market"
    limit_price: float | None = None
    time_in_force: Literal["day", "ioc", "gtc"] = "day"
    mode: Mode
    strategy_id: str


class BrokerOrderResponse(StrictModel):
    broker_order_id: str | None
    local_order_id: str
    status: OrderStatus
    message: str = ""
    submitted_at: datetime | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class FillEvent(StrictModel):
    fill_id: str
    order_id: str
    timestamp: datetime
    symbol: str
    side: Side
    quantity: float
    price: float
    fee: float = 0.0
    liquidity: Literal["maker", "taker", "unknown"] = "unknown"


class PositionSnapshot(StrictModel):
    timestamp: datetime
    symbol: str
    quantity: float
    avg_price: float
    market_price: float
    market_value: float
    unrealized_pnl: float


class AccountSnapshot(StrictModel):
    timestamp: datetime
    account_id: str
    cash: float
    buying_power: float
    equity: float
    gross_exposure: float
    net_exposure: float
    positions: list[PositionSnapshot]
    source: str
    healthy: bool = True


class AttributionRecord(StrictModel):
    timestamp: datetime
    strategy_id: str | None = None
    agent_id: str | None = None
    symbol: str | None = None
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    cost: float = 0.0
    regime: Regime = Regime.UNKNOWN


class AgentPerformance(StrictModel):
    agent_id: str
    as_of: datetime
    reputation: float = Field(ge=0.0, le=1.0, default=0.5)
    sample_count: int = 0
    net_pnl: float = 0.0
    hit_rate: float | None = None
    cooldown_until: datetime | None = None
    enabled: bool = True


class IncidentReport(StrictModel):
    incident_id: str
    timestamp: datetime
    severity: Literal["info", "warning", "critical"]
    code: str
    message: str
    halt_trading: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


class KillSwitchEvent(StrictModel):
    timestamp: datetime
    engaged: bool
    reason: str
    source: str


class BrokerCapabilities(StrictModel):
    equities_long: bool = True
    options_long: bool = False
    short_selling: bool = False
    crypto: bool = False
    margin_borrow: bool = False
    fractional_shares: bool = True
    cancel: bool = True
    replace: bool = False
    streaming: bool = False
    paper_trading: bool = True
    agentic_account: bool = False
    connected: bool = False
