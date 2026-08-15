from trading_agent.brokers.simulated import SimulatedBroker
from trading_agent.db import PositionRow
from trading_agent.system import SystemHalt, TradingSystem
from tests.conftest import intent, make_exec, mem_settings


def test_reconciliation_mismatch_halts():
    exe, broker, risk, settings = make_exec()
    exe.handle_intent(intent(qty=1, notional=100), broker.account(), 100, 1, 1e12, 0, 0.1)
    broker.lots["SPY"] = (99.0, 100.0)
    ok = exe.reconcile()
    assert not ok
    assert risk.halted


def test_restart_syncs_broker_state():
    broker = SimulatedBroker(cash=8000, prices={"SPY": 100})
    broker.lots["SPY"] = (5.0, 100.0)
    exe, broker, _, _ = make_exec(broker=broker)
    account = exe.startup_sync()
    assert any(p.symbol == "SPY" and abs(p.quantity - 5) < 1e-9 for p in account.positions)
    with exe.sessions() as session:
        row = session.get(PositionRow, "SPY")
        assert row is not None
        assert abs(row.quantity - 5) < 1e-9


def test_broker_disconnect_blocks():
    exe, broker, risk, _ = make_exec()
    broker.disconnect()
    risk.broker_ok = False
    d, _ = exe.handle_intent(intent(), broker.account(), 100, 1, 1e12, 0, 0.1)
    assert not d.allowed


def test_live_system_refuses_without_connection():
    settings = mem_settings(mode="live", enable_live=True)
    try:
        TradingSystem(settings)
        raised = False
    except SystemHalt:
        raised = True
    assert raised


def test_live_env_protection():
    settings = mem_settings(mode="live", enable_live=False)
    try:
        settings.assert_not_accidental_live()
        ok = True
    except RuntimeError:
        ok = False
    assert not ok
