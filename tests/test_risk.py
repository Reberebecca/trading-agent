from datetime import datetime, timedelta

from trading_agent.risk import HardRiskGateway
from trading_agent.schemas import Mode, Side
from tests.conftest import intent, make_exec, mem_settings


def test_rejects_over_notional():
    exe, broker, risk, settings = make_exec()
    big = intent(notional=settings.risk.max_order_notional + 10, qty=20)
    decision, order = exe.handle_intent(big, broker.account(), 100, 1, 1e12, 0, 0.1)
    assert not decision.allowed
    assert order is None
    assert any("notional" in r for r in decision.reasons)


def test_daily_loss_limit():
    exe, broker, risk, settings = make_exec()
    risk.daily_pnl = -settings.risk.max_daily_loss
    decision, _ = exe.handle_intent(intent(), broker.account(), 100, 1, 1e12, 0, 0.1)
    assert not decision.allowed
    assert any("daily loss" in r for r in decision.reasons)


def test_stale_data():
    exe, broker, risk, settings = make_exec()
    decision, _ = exe.handle_intent(
        intent(), broker.account(), 100, 1, 1e12, settings.risk.max_data_age_seconds + 1, 0.1
    )
    assert not decision.allowed
    assert any("stale" in r for r in decision.reasons)


def test_kill_switch_blocks():
    exe, broker, risk, settings = make_exec()
    risk.engage_kill("test")
    decision, _ = exe.handle_intent(intent(), broker.account(), 100, 1, 1e12, 0, 0.1)
    assert not decision.allowed
    assert any("kill" in r for r in decision.reasons)


def test_market_closed():
    exe, broker, risk, settings = make_exec()
    risk.market_open = False
    decision, _ = exe.handle_intent(intent(), broker.account(), 100, 1, 1e12, 0, 0.1)
    assert not decision.allowed


def test_live_blocked_without_flag():
    settings = mem_settings(mode="paper", enable_live=False)
    exe, broker, risk, _ = make_exec(settings)
    live_intent = intent(mode=Mode.LIVE)
    decision, _ = exe.handle_intent(live_intent, broker.account(), 100, 1, 1e12, 0, 0.1)
    assert not decision.allowed


def test_illegal_quantity():
    exe, broker, risk, settings = make_exec()
    bad = intent(qty=0)
    bad.quantity = 0
    bad.notional = 50
    decision, _ = exe.handle_intent(bad, broker.account(), 100, 1, 1e12, 0, 0.1)
    assert not decision.allowed


def test_wide_spread():
    exe, broker, risk, settings = make_exec()
    decision, _ = exe.handle_intent(
        intent(), broker.account(), 100, settings.risk.max_spread_bps + 1, 1e12, 0, 0.1
    )
    assert not decision.allowed


def test_clock_resets_repeats_next_day():
    settings = mem_settings()
    risk = HardRiskGateway(settings)
    day = datetime(2024, 1, 3, 15, 30)
    risk.advance_clock(day, 10_000)
    risk._repeats["SPY:buy"] = 3
    risk.turnover = 1.5
    risk.advance_clock(day + timedelta(days=1), 9_900)
    assert risk._repeats == {}
    assert risk.turnover == 0.0
    assert risk.daily_pnl == 0.0
