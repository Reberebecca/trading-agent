from trading_agent.agents import TechnicalAgent
from trading_agent.features import compute_features
from trading_agent.schemas import FeatureSnapshot, SignalDirection, utcnow
from trading_agent.strategies import RelativeValueStrategy, default_strategies
import pandas as pd
import numpy as np


def _feat(symbol: str, lookback_return: float) -> FeatureSnapshot:
    return FeatureSnapshot(
        symbol=symbol,
        timestamp=utcnow(),
        lookback=20,
        lookback_return=lookback_return,
        realized_vol=0.15,
    )


def test_relative_value_buys_laggard_only():
    feats = {
        "SPY": _feat("SPY", 0.02),
        "QQQ": _feat("QQQ", -0.03),
        "IWM": _feat("IWM", 0.01),
        "TLT": _feat("TLT", -0.08),
    }
    signals = {s.symbol: s for s in RelativeValueStrategy().generate_universe(feats)}
    assert signals["QQQ"].signal == SignalDirection.LONG
    assert signals["SPY"].signal == SignalDirection.FLAT
    assert signals["IWM"].signal == SignalDirection.FLAT
    assert "TLT" not in signals
    assert all(s.signal != SignalDirection.SHORT for s in signals.values())


def test_relative_value_needs_three_peers():
    feats = {"SPY": _feat("SPY", -0.04), "QQQ": _feat("QQQ", 0.03)}
    signals = RelativeValueStrategy().generate_universe(feats)
    assert signals
    assert all(s.signal == SignalDirection.FLAT for s in signals)
    assert all(s.disable_reason == "insufficient universe" for s in signals)


def test_relative_value_skips_tight_dispersion():
    feats = {
        "SPY": _feat("SPY", 0.010),
        "QQQ": _feat("QQQ", 0.011),
        "IWM": _feat("IWM", 0.009),
    }
    signals = RelativeValueStrategy().generate_universe(feats)
    assert all(s.signal == SignalDirection.FLAT for s in signals)


def test_relative_value_single_name_is_inert():
    sig = RelativeValueStrategy().generate(_feat("QQQ", -0.05))
    assert sig.signal == SignalDirection.FLAT
    assert sig.disable_reason == "needs cross-section"


def test_lookback_return_is_window_total():
    closes = pd.Series(np.linspace(100, 90, 20))
    feat = compute_features("SPY", closes, None, 20)
    assert feat.lookback_return is not None
    assert feat.lookback_return < -0.09


def test_default_strategies_include_relative_value():
    ids = [s.strategy_id for s in default_strategies()]
    assert "relative_value_v1" in ids


def test_technical_agent_ranks_relative_value_once():
    feats = {
        "SPY": _feat("SPY", 0.02),
        "QQQ": _feat("QQQ", -0.03),
        "IWM": _feat("IWM", 0.01),
    }
    out = TechnicalAgent(default_strategies()).run(feats)
    rv = [s for s in out if s.strategy_id == "relative_value_v1"]
    assert len(rv) == 3
    assert sum(1 for s in rv if s.signal == SignalDirection.LONG) == 1
