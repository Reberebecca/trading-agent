from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timedelta

from trading_agent.schemas import (
    AgentPerformance,
    AgentSignal,
    FeatureSnapshot,
    MarketSnapshot,
    Regime,
    ResearchEvidence,
    SignalDirection,
    StrategySignal,
    utcnow,
)
from trading_agent.security import sanitize_untrusted
from trading_agent.strategies import Strategy
from trading_agent.util import new_id


class Agent(ABC):
    agent_id: str
    version: str = "1.0.0"
    timeout_seconds: float = 2.0

    def __init__(self) -> None:
        self.enabled = True
        self.performance = AgentPerformance(
            agent_id=self.agent_id, as_of=utcnow(), reputation=0.5, sample_count=0
        )

    @abstractmethod
    def run(self, **kwargs) -> object: ...

    def degrade(self, pnl: float) -> None:
        # Slow reputation updates; a handful of trades cannot spike weight.
        n = self.performance.sample_count
        adj = 0.02 if pnl > 0 else -0.02
        if n < 20:
            adj *= 0.25
        self.performance.sample_count = n + 1
        self.performance.net_pnl += pnl
        self.performance.reputation = min(0.9, max(0.05, self.performance.reputation + adj))
        if self.performance.reputation < 0.15:
            self.performance.enabled = False
            self.performance.cooldown_until = utcnow() + timedelta(days=7)
            self.enabled = False


class DataIntegrityAgent(Agent):
    agent_id = "data_integrity_v1"

    def run(self, snapshots: list[MarketSnapshot], max_age: float) -> dict:
        reasons = []
        for snap in snapshots:
            if snap.close <= 0 or snap.high < snap.low:
                reasons.append(f"{snap.symbol}: bad OHLC")
            if snap.data_freshness_seconds > max_age:
                reasons.append(f"{snap.symbol}: stale")
            if snap.volume < 0:
                reasons.append(f"{snap.symbol}: negative volume")
        ok = not reasons
        return {"ok": ok, "reasons": reasons, "agent_id": self.agent_id, "model_version": self.version}


class TechnicalAgent(Agent):
    agent_id = "technical_v1"

    def __init__(self, strategies: list[Strategy]) -> None:
        super().__init__()
        self.strategies = strategies

    def run(self, features: dict[str, FeatureSnapshot]) -> list[StrategySignal]:
        out: list[StrategySignal] = []
        for strat in self.strategies:
            out.extend(strat.generate_universe(features))
        return out


class RegimeAgent(Agent):
    agent_id = "regime_v1"

    def run(self, features: dict[str, FeatureSnapshot]) -> Regime:
        vols = [f.realized_vol for f in features.values() if f.realized_vol]
        if not vols:
            return Regime.UNKNOWN
        avg = sum(vols) / len(vols)
        if avg > 0.25:
            return Regime.HIGH_VOL
        if avg < 0.12:
            return Regime.LOW_VOL
        slopes = []
        for f in features.values():
            if f.sma_fast and f.sma_slow:
                slopes.append(f.sma_fast / f.sma_slow - 1)
        if slopes and sum(slopes) / len(slopes) < -0.01:
            return Regime.RISK_OFF
        return Regime.RISK_ON


class AdversarialCriticAgent(Agent):
    agent_id = "adversarial_critic_v1"

    def run(self, signals: list[StrategySignal], regime: Regime) -> list[AgentSignal]:
        out: list[AgentSignal] = []
        for sig in signals:
            invalidators = []
            if regime == Regime.HIGH_VOL and sig.strategy_id.startswith("mean_reversion"):
                invalidators.append("high_vol_mean_reversion_fragile")
            if regime == Regime.RISK_OFF and sig.strategy_id.startswith("relative_value"):
                invalidators.append("risk_off_relative_value_fragile")
            if sig.features.spread if False else False:
                pass
            if sig.confidence < 0.35:
                invalidators.append("low_confidence")
            direction = SignalDirection.FLAT if invalidators else sig.signal
            out.append(
                AgentSignal(
                    agent_id=self.agent_id,
                    timestamp=utcnow(),
                    symbol=sig.symbol,
                    signal=direction,
                    horizon_minutes=sig.horizon_minutes,
                    expected_return=sig.expected_return * (0.5 if invalidators else 1.0),
                    expected_volatility=sig.expected_volatility,
                    confidence=max(0.05, sig.confidence - 0.15 * len(invalidators)),
                    data_freshness_seconds=0,
                    regime=regime,
                    invalidators=invalidators,
                    model_version=self.version,
                    rationale="deterministic critique",
                )
            )
        return out


class NewsEventAgent(Agent):
    agent_id = "news_event_v1"

    def run(self, texts: list[tuple[str, str, str]]) -> list[ResearchEvidence]:
        # texts: (source, symbol, raw). Untrusted. Never executable.
        evidence: list[ResearchEvidence] = []
        for source, symbol, raw in texts:
            cleaned = sanitize_untrusted(raw, source=source)
            if cleaned["injection_flagged"]:
                continue
            evidence.append(
                ResearchEvidence(
                    evidence_id=new_id("ev"),
                    source=source,
                    timestamp=utcnow(),
                    symbol=symbol,
                    summary=cleaned["summary"],
                    sentiment=None,
                    untrusted=True,
                    raw_hash=cleaned["raw_hash"],
                )
            )
        return evidence


class PortfolioSupervisorAgent(Agent):
    agent_id = "portfolio_supervisor_v1"

    def run(self, notes: list[str]) -> dict:
        return {"agent_id": self.agent_id, "ok": True, "notes": notes, "model_version": self.version}


class RiskSupervisorAgent(Agent):
    agent_id = "risk_supervisor_v1"

    def run(self, reasons: list[str]) -> dict:
        # Advisory only. Cannot change hard limits.
        return {
            "agent_id": self.agent_id,
            "advisory": True,
            "can_override_hard_limits": False,
            "reasons": reasons,
            "model_version": self.version,
        }


class PostTradeReviewAgent(Agent):
    agent_id = "post_trade_review_v1"

    def run(self, fills: list[dict]) -> dict:
        return {
            "agent_id": self.agent_id,
            "n_fills": len(fills),
            "notes": "review recorded",
            "model_version": self.version,
        }


class Orchestrator:
    """Hierarchical + event-driven. Not every agent runs every tick."""

    def __init__(self, strategies: list[Strategy]) -> None:
        self.data = DataIntegrityAgent()
        self.technical = TechnicalAgent(strategies)
        self.regime = RegimeAgent()
        self.critic = AdversarialCriticAgent()
        self.news = NewsEventAgent()
        self.portfolio_supervisor = PortfolioSupervisorAgent()
        self.risk_supervisor = RiskSupervisorAgent()
        self.post_trade = PostTradeReviewAgent()
        self.high_vol = False

    def agents(self) -> list[Agent]:
        return [
            self.data,
            self.technical,
            self.regime,
            self.critic,
            self.news,
            self.portfolio_supervisor,
            self.risk_supervisor,
            self.post_trade,
        ]

    def reputations(self) -> dict[str, float]:
        return {a.agent_id: a.performance.reputation for a in self.agents() if a.enabled}
