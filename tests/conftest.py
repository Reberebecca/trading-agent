from __future__ import annotations

import pytest

from trading_agent.brokers.simulated import SimulatedBroker
from trading_agent.db import make_session_factory
from trading_agent.events import EventBus
from trading_agent.execution import ExecutionService
from trading_agent.risk import HardRiskGateway
from trading_agent.schemas import Mode, Side, TradeIntent, utcnow
from trading_agent.settings import Settings
from trading_agent.util import idempotency_key, new_id


def mem_settings(**kwargs) -> Settings:
    base = dict(
        mode="paper",
        database_url="sqlite:///:memory:",
        starting_cash=10_000,
        enable_live=False,
    )
    base.update(kwargs)
    s = Settings(**base)
    s.risk.min_adv_notional = 1.0
    s.risk.max_data_age_seconds = 10**6
    return s


def make_exec(settings: Settings | None = None, broker: SimulatedBroker | None = None):
    settings = settings or mem_settings()
    broker = broker or SimulatedBroker(cash=settings.starting_cash, prices={"SPY": 100.0})
    sessions = make_session_factory(settings)
    bus = EventBus()
    risk = HardRiskGateway(settings)
    risk.market_open = True
    exe = ExecutionService(broker, risk, sessions, bus, Mode.PAPER)
    exe.startup_sync()
    return exe, broker, risk, settings


def intent(symbol="SPY", side=Side.BUY, notional=50.0, qty=0.5, key=None, mode=Mode.PAPER) -> TradeIntent:
    iid = new_id("int")
    return TradeIntent(
        intent_id=iid,
        timestamp=utcnow(),
        symbol=symbol,
        side=side,
        notional=notional,
        quantity=qty,
        strategy_id="test",
        idempotency_key=key or idempotency_key(iid, symbol, side.value, qty),
        mode=mode,
        reason="test",
    )
