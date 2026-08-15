from trading_agent.backtest import Backtester, generate_synthetic_bars, leakage_check
from trading_agent.settings import Settings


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
