from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from trading_agent.features import compute_features
from trading_agent.schemas import FeatureSnapshot, SignalDirection, StrategySignal


class Strategy(ABC):
    strategy_id: str
    version: str = "1.0.0"
    horizon_minutes: int = 390

    @abstractmethod
    def generate(self, features: FeatureSnapshot) -> StrategySignal: ...


def _sig(
    strategy: Strategy,
    features: FeatureSnapshot,
    direction: SignalDirection,
    strength: float,
    expected_return: float,
    confidence: float,
    disable: str | None = None,
) -> StrategySignal:
    vol = features.realized_vol or 0.15
    return StrategySignal(
        strategy_id=strategy.strategy_id,
        timestamp=features.timestamp,
        symbol=features.symbol,
        signal=direction,
        strength=strength,
        horizon_minutes=strategy.horizon_minutes,
        expected_return=expected_return,
        expected_volatility=vol,
        confidence=confidence,
        features=features,
        disable_reason=disable,
        model_version=strategy.version,
    )


class MeanReversionStrategy(Strategy):
    strategy_id = "mean_reversion_v1"

    def __init__(self, entry_z: float = -1.5, exit_z: float = 0.0) -> None:
        self.entry_z = entry_z
        self.exit_z = exit_z

    def generate(self, features: FeatureSnapshot) -> StrategySignal:
        z = features.zscore
        if z is None:
            return _sig(self, features, SignalDirection.FLAT, 0, 0, 0.1, "insufficient data")
        if z <= self.entry_z:
            return _sig(self, features, SignalDirection.LONG, abs(z), 0.004, min(0.8, 0.4 + abs(z) / 5))
        if z >= 1.5:
            return _sig(self, features, SignalDirection.FLAT, z, 0, 0.3, "overextended up")
        return _sig(self, features, SignalDirection.FLAT, 0, 0, 0.2)


class DualMAMomentumStrategy(Strategy):
    strategy_id = "dual_ma_momentum_v1"

    def generate(self, features: FeatureSnapshot) -> StrategySignal:
        if features.sma_fast is None or features.sma_slow is None:
            return _sig(self, features, SignalDirection.FLAT, 0, 0, 0.1, "insufficient data")
        if features.sma_fast > features.sma_slow:
            edge = (features.sma_fast / features.sma_slow) - 1
            return _sig(self, features, SignalDirection.LONG, edge, min(0.006, edge), 0.55)
        return _sig(self, features, SignalDirection.FLAT, 0, 0, 0.2)


class OvernightDriftStrategy(Strategy):
    strategy_id = "overnight_drift_v1"
    horizon_minutes = 60

    def generate(self, features: FeatureSnapshot) -> StrategySignal:
        r = features.overnight_return
        if r is None:
            return _sig(self, features, SignalDirection.FLAT, 0, 0, 0.1, "insufficient data")
        # Fade large overnight gaps; follow modest positive drift.
        if r <= -0.015:
            return _sig(self, features, SignalDirection.LONG, abs(r), 0.003, 0.5)
        if 0 < r < 0.004:
            return _sig(self, features, SignalDirection.LONG, r, 0.0015, 0.4)
        return _sig(self, features, SignalDirection.FLAT, 0, 0, 0.2)


class CrossSectionalMomentumStrategy(Strategy):
    strategy_id = "xs_momentum_v1"

    def generate(self, features: FeatureSnapshot) -> StrategySignal:
        # Rank is applied in the orchestrator; here use overnight+sma slope as proxy.
        if features.sma_fast is None or features.sma_slow is None:
            return _sig(self, features, SignalDirection.FLAT, 0, 0, 0.1, "insufficient data")
        slope = features.sma_fast / features.sma_slow - 1
        if slope > 0.002:
            return _sig(self, features, SignalDirection.LONG, slope, min(0.005, slope), 0.5)
        return _sig(self, features, SignalDirection.FLAT, 0, 0, 0.2)


def default_strategies() -> list[Strategy]:
    return [
        MeanReversionStrategy(),
        DualMAMomentumStrategy(),
        OvernightDriftStrategy(),
        CrossSectionalMomentumStrategy(),
    ]


def features_from_frame(symbol: str, frame: pd.DataFrame, lookback: int) -> FeatureSnapshot:
    return compute_features(symbol, frame["close"], frame.get("volume"), lookback)
