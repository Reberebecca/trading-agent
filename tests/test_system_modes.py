from fastapi.testclient import TestClient

from trading_agent.app import app
from trading_agent.brokers.robinhood import ROBINHOOD_CAPABILITIES, RobinhoodBroker
from trading_agent.schemas import ExecutableOrder, Mode, Side, utcnow
from trading_agent.settings import load_yaml_settings
from trading_agent.system import TradingSystem
from tests.conftest import mem_settings
from trading_agent.backtest import generate_synthetic_bars
from trading_agent.features import bars_to_snapshots


def test_yaml_config_loads():
    s = load_yaml_settings()
    assert s.mode in {"paper", "shadow", "backtest", "historical_replay", "live"}
    assert s.risk.max_daily_loss > 0


def test_robinhood_adapter_is_disabled_and_honest():
    broker = RobinhoodBroker(connected=False)
    caps = broker.capabilities()
    assert caps.equities_long is True
    assert caps.short_selling is False
    assert caps.crypto is False
    assert caps.connected is False
    assert ROBINHOOD_CAPABILITIES.options_long is True
    order = ExecutableOrder(
        order_id="x",
        intent_id="y",
        idempotency_key="z",
        timestamp=utcnow(),
        symbol="SPY",
        side=Side.BUY,
        quantity=1,
        notional=100,
        mode=Mode.LIVE,
        strategy_id="t",
    )
    resp = broker.submit(order)
    assert "not connected" in resp.message.lower() or "disabled" in resp.message.lower()


def test_paper_and_shadow_modes():
    bars = generate_synthetic_bars(["SPY"], n=50)
    frame = bars["SPY"].iloc[-25:]
    snaps = bars_to_snapshots("SPY", frame.iloc[[-1]], source="test")
    snaps[0].data_freshness_seconds = 0
    for mode in ("shadow", "paper"):
        settings = mem_settings(mode=mode, universe=["SPY"])
        settings.risk.min_adv_notional = 1.0
        settings.risk.max_data_age_seconds = 10**6
        sys = TradingSystem(settings)
        out = sys.run_bar(snaps, {"SPY": frame})
        assert "status" in out or "skipped" in out


def test_api_health_and_live_locked():
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    live = client.post("/live")
    assert live.status_code == 403
