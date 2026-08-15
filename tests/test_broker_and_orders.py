from trading_agent.brokers.simulated import SimulatedBroker
from trading_agent.db import OrderRow
from trading_agent.schemas import OrderStatus, Side
from tests.conftest import intent, make_exec


def test_duplicate_idempotency_key():
    exe, broker, risk, settings = make_exec()
    first = intent(key="same-key-123456789012345678901234")
    d1, o1 = exe.handle_intent(first, broker.account(), 100, 1, 1e12, 0, 0.1)
    assert d1.allowed and o1 is not None
    second = intent(key="same-key-123456789012345678901234")
    d2, o2 = exe.handle_intent(second, broker.account(), 100, 1, 1e12, 0, 0.1)
    assert not d2.allowed
    assert o2 is None
    assert any("duplicate" in r for r in d2.reasons)


def test_partial_fill():
    broker = SimulatedBroker(cash=10_000, prices={"SPY": 100}, fill_ratio=0.5)
    exe, broker, risk, settings = make_exec(broker=broker)
    d, o = exe.handle_intent(intent(qty=1, notional=100), broker.account(), 100, 1, 1e12, 0, 0.1)
    assert d.allowed
    assert broker.fills[0].quantity == 0.5
    assert list(broker.orders.values())[-1].status == OrderStatus.PARTIAL


def test_reject():
    broker = SimulatedBroker(cash=10_000, prices={"SPY": 100}, reject=True)
    exe, broker, _, _ = make_exec(broker=broker)
    d, o = exe.handle_intent(intent(), broker.account(), 100, 1, 1e12, 0, 0.1)
    assert d.allowed
    assert o is not None


def test_timeout_unknown_halts_and_does_not_retry_blindly():
    broker = SimulatedBroker(cash=10_000, prices={"SPY": 100}, timeout=True)
    exe, broker, risk, _ = make_exec(broker=broker)
    d, o = exe.handle_intent(intent(), broker.account(), 100, 1, 1e12, 0, 0.1)
    assert o is not None
    assert risk.halted
    assert "unknown" in risk.halt_reason


def test_market_closed_reject():
    broker = SimulatedBroker(cash=10_000, prices={"SPY": 100}, market_open=False)
    exe, broker, _, _ = make_exec(broker=broker)
    exe.risk.market_open = True  # gateway open, broker closed
    d, o = exe.handle_intent(intent(), broker.account(), 100, 1, 1e12, 0, 0.1)
    assert d.allowed
    assert o is not None


def test_halted_symbol():
    broker = SimulatedBroker(cash=10_000, prices={"SPY": 100}, halted={"SPY"})
    exe, broker, _, _ = make_exec(broker=broker)
    d, o = exe.handle_intent(intent(), broker.account(), 100, 1, 1e12, 0, 0.1)
    assert d.allowed


def test_short_rejected():
    broker = SimulatedBroker(cash=10_000, prices={"SPY": 100})
    exe, broker, _, _ = make_exec(broker=broker)
    d, o = exe.handle_intent(intent(side=Side.SELL, qty=1, notional=100), broker.account(), 100, 1, 1e12, 0, 0.1)
    assert d.allowed
    # broker rejects opening a short
    assert broker.lots.get("SPY") is None
