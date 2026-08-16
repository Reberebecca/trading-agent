from trading_agent.backtest import Backtester, generate_synthetic_bars, leakage_check
from trading_agent.portfolio import PortfolioEngine
from trading_agent.schemas import AccountSnapshot, Mode, TargetPortfolio, TargetPosition, utcnow
from trading_agent.settings import Settings
from trading_agent.strategies import MeanReversionStrategy


def test_backtest_runs_and_splits():
    settings = Settings(mode="backtest", database_url="sqlite:///:memory:", starting_cash=10_000)
    settings.risk.min_adv_notional = 1.0
    settings.risk.max_data_age_seconds = 10**9
    settings.risk.max_order_notional = 2000
    result = Backtester(settings).run()
    assert result["mode"] == "backtest"
    assert result["splits"]["train"] > 0
    assert result["test"]["n_bars"] >= 0
    assert "disclaimer" in result


def test_no_lookahead_leakage():
    bars = generate_synthetic_bars(["SPY"], n=60)
    errors = leakage_check(bars, lookback=10)
    assert errors == []


def test_intents_clip_to_max_order_notional():
    settings = Settings(mode="backtest", database_url="sqlite:///:memory:")
    settings.risk.max_order_notional = 500
    engine = PortfolioEngine(settings)
    account = AccountSnapshot(
        timestamp=utcnow(),
        account_id="t",
        cash=10_000,
        buying_power=10_000,
        equity=10_000,
        gross_exposure=0,
        net_exposure=0,
        positions=[],
        source="test",
    )
    target = TargetPortfolio(
        timestamp=utcnow(),
        cash=10_000,
        equity=10_000,
        positions=[
            TargetPosition(symbol="SPY", target_notional=1200, target_qty=12, current_qty=0.0)
        ],
        gross_exposure=1200,
        net_exposure=1200,
    )
    out = engine.intents(target, account, {"SPY": 100.0}, Mode.BACKTEST)
    assert len(out) == 1
    assert out[0].notional == 500


def test_single_sleeve_runs():
    settings = Settings(mode="backtest", database_url="sqlite:///:memory:", starting_cash=10_000)
    settings.risk.min_adv_notional = 1.0
    settings.risk.max_data_age_seconds = 10**9
    settings.risk.max_order_notional = 2000
    bars = generate_synthetic_bars(["SPY", "QQQ", "IWM"], n=80)
    dates = sorted(bars["SPY"].index)
    stats = Backtester(settings)._walk(bars, dates, 10_000, [MeanReversionStrategy()])
    assert stats["n_bars"] > 0
    assert "total_return" in stats
