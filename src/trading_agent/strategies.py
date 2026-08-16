from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from trading_agent.features import compute_features
from trading_agent.schemas import FeatureSnapshot, SignalDirection, StrategySignal

# Equity index ETFs that share a market factor. Bonds/gold are excluded on purpose.
EQUITY_INDEX_PEERS = frozenset(
    {"SPY", "QQQ", "IWM", "DIA", "MDY", "IJH", "IJR", "VTI", "VO", "VB", "RSP"}
)


class Strategy(ABC):
    strategy_id: str
    version: str = "1.0.0"
    horizon_minutes: int = 390

    @abstractmethod
    def generate(self, features: FeatureSnapshot) -> StrategySignal: ...

    def generate_universe(self, features: dict[str, FeatureSnapshot]) -> list[StrategySignal]:
        return [self.generate(feat) for feat in features.values()]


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


class RelativeValueStrategy(Strategy):
    """Long-only residual vs an equal-weight equity-index basket. Never shorts leaders."""

    strategy_id = "relative_value_v1"
    horizon_minutes = 8190  # ~21 trading days; P&L is meant to be judged over 1-2 months

    def __init__(
        self,
        peers: frozenset[str] | None = None,
        min_names: int = 3,
        entry_residual: float = -0.01,
        min_dispersion: float = 0.005,
    ) -> None:
        self.peers = peers or EQUITY_INDEX_PEERS
        self.min_names = min_names
        self.entry_residual = entry_residual
        self.min_dispersion = min_dispersion

    def generate(self, features: FeatureSnapshot) -> StrategySignal:
        return _sig(self, features, SignalDirection.FLAT, 0, 0, 0.1, "needs cross-section")

    def generate_universe(self, features: dict[str, FeatureSnapshot]) -> list[StrategySignal]:
        eligible: dict[str, FeatureSnapshot] = {}
        for symbol, feat in features.items():
            if symbol not in self.peers or feat.lookback_return is None:
                continue
            eligible[symbol] = feat
        if len(eligible) < self.min_names:
            return [
                _sig(self, feat, SignalDirection.FLAT, 0, 0, 0.1, "insufficient universe")
                for feat in eligible.values()
            ]

        returns = {s: feat.lookback_return for s, feat in eligible.items()}
        basket = sum(returns.values()) / len(returns)
        residuals = {s: r - basket for s, r in returns.items()}
        disp = float(pd.Series(residuals).std(ddof=0))
        n_long = max(1, len(eligible) // 3)
        ranked = sorted(residuals.items(), key=lambda kv: kv[1])
        long_names = {
            symbol
            for i, (symbol, residual) in enumerate(ranked)
            if i < n_long and residual <= self.entry_residual and disp >= self.min_dispersion
        }

        out: list[StrategySignal] = []
        for symbol, feat in eligible.items():
            residual = residuals[symbol]
            tagged = feat.model_copy(update={"extras": {**feat.extras, "rv_residual": residual}})
            if symbol in long_names:
                edge = min(0.006, abs(residual) * 0.25)
                out.append(
                    _sig(
                        self,
                        tagged,
                        SignalDirection.LONG,
                        abs(residual),
                        edge,
                        min(0.7, 0.45 + abs(residual) * 5),
                    )
                )
            else:
                out.append(_sig(self, tagged, SignalDirection.FLAT, 0, 0, 0.2))
        return out


def default_strategies() -> list[Strategy]:
    return [
        MeanReversionStrategy(),
        DualMAMomentumStrategy(),
        OvernightDriftStrategy(),
        CrossSectionalMomentumStrategy(),
        RelativeValueStrategy(),
    ]


def named_sleeves() -> list[tuple[str, str, list[Strategy]]]:
    return [
        ("mean_reversion_v1", "Mean reversion", [MeanReversionStrategy()]),
        ("dual_ma_momentum_v1", "Dual moving-average momentum", [DualMAMomentumStrategy()]),
        ("overnight_drift_v1", "Overnight drift", [OvernightDriftStrategy()]),
        ("xs_momentum_v1", "Cross-sectional momentum proxy", [CrossSectionalMomentumStrategy()]),
        ("relative_value_v1", "Long-only relative value", [RelativeValueStrategy()]),
        ("combined_agent", "Full trading agent", default_strategies()),
    ]


def features_from_frame(symbol: str, frame: pd.DataFrame, lookback: int) -> FeatureSnapshot:
    return compute_features(symbol, frame["close"], frame.get("volume"), lookback)
