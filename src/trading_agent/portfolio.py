from __future__ import annotations

import numpy as np

from trading_agent.schemas import (
    AccountSnapshot,
    AgentSignal,
    Side,
    StrategySignal,
    TargetPortfolio,
    TargetPosition,
    TradeIntent,
    utcnow,
)
from trading_agent.settings import Settings
from trading_agent.util import idempotency_key, new_id


def fractional_kelly(edge: float, variance: float, fraction: float) -> float:
    if variance <= 1e-12 or edge <= 0:
        return 0.0
    full = edge / variance
    return max(0.0, min(1.0, full * fraction))


class PortfolioEngine:
    """Conservative mix: volatility targeting + fractional Kelly. No full Kelly."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def build(
        self,
        account: AccountSnapshot,
        signals: list[StrategySignal],
        agent_signals: list[AgentSignal],
        reputations: dict[str, float] | None = None,
        prices: dict[str, float] | None = None,
        drawdown: float = 0.0,
    ) -> TargetPortfolio:
        reputations = reputations or {}
        prices = prices or {}
        by_symbol: dict[str, float] = {}
        notes: list[str] = []
        equity = max(account.equity, 1.0)
        dd_scale = max(0.25, 1.0 - drawdown * 3)

        for sig in signals:
            if sig.disable_reason or sig.signal.value == "flat":
                continue
            if sig.signal.value == "short":
                notes.append(f"{sig.symbol}: short skipped (retail long-only)")
                continue
            vol = max(sig.expected_volatility, 0.05)
            vol_w = self.settings.vol_target / vol
            kelly_w = fractional_kelly(
                max(sig.expected_return, 0.0),
                vol**2,
                self.settings.fractional_kelly,
            )
            conf = sig.confidence
            w = min(self.settings.risk.max_position_pct, vol_w * 0.25 + kelly_w * 0.5) * conf * dd_scale
            by_symbol[sig.symbol] = by_symbol.get(sig.symbol, 0.0) + w
            notes.append(f"{sig.strategy_id}->{sig.symbol} w={w:.3f}")

        for ag in agent_signals:
            if ag.signal.value != "long":
                continue
            rep = reputations.get(ag.agent_id, 0.5)
            by_symbol[ag.symbol] = by_symbol.get(ag.symbol, 0.0) + 0.02 * ag.confidence * rep

        # Normalize gross
        gross = sum(abs(v) for v in by_symbol.values())
        cap = self.settings.risk.max_gross_exposure
        if gross > cap and gross > 0:
            scale = cap / gross
            by_symbol = {k: v * scale for k, v in by_symbol.items()}
            notes.append("gross exposure scaled")

        positions: list[TargetPosition] = []
        current = {p.symbol: p.quantity for p in account.positions}
        current_px = {p.symbol: p.market_price for p in account.positions}
        current_px.update(prices)
        for symbol, weight in by_symbol.items():
            px = current_px.get(symbol, 0.0)
            notional = max(0.0, weight) * equity
            qty = 0.0 if px <= 0 else notional / px
            positions.append(
                TargetPosition(
                    symbol=symbol,
                    target_notional=notional,
                    target_qty=qty,
                    current_qty=current.get(symbol, 0.0),
                    strategy_weights={symbol: weight},
                )
            )
        gross_n = sum(abs(p.target_notional) for p in positions)
        net_n = sum(p.target_notional for p in positions)
        return TargetPortfolio(
            timestamp=utcnow(),
            cash=account.cash,
            equity=account.equity,
            positions=positions,
            gross_exposure=gross_n,
            net_exposure=net_n,
            notes=notes,
        )

    def intents(
        self,
        portfolio: TargetPortfolio,
        account: AccountSnapshot,
        prices: dict[str, float],
        mode,
        min_trade_notional: float = 25.0,
    ) -> list[TradeIntent]:
        current = {p.symbol: p.market_value for p in account.positions}
        out: list[TradeIntent] = []
        for pos in portfolio.positions:
            px = prices.get(pos.symbol, 0.0)
            if px <= 0:
                continue
            cur = current.get(pos.symbol, 0.0)
            delta = pos.target_notional - cur
            if abs(delta) < min_trade_notional:
                continue
            side = Side.BUY if delta > 0 else Side.SELL
            cap = self.settings.risk.max_order_notional
            notional = min(abs(delta), cap)
            if side == Side.SELL:
                notional = min(notional, max(cur, 0.0))
            if notional < min_trade_notional:
                continue
            qty = notional / px
            intent_id = new_id("int")
            key = idempotency_key(intent_id, pos.symbol, side.value, qty)
            out.append(
                TradeIntent(
                    intent_id=intent_id,
                    timestamp=utcnow(),
                    symbol=pos.symbol,
                    side=side,
                    notional=notional,
                    quantity=qty,
                    strategy_id="portfolio",
                    idempotency_key=key,
                    mode=mode,
                    reason="rebalance to target",
                )
            )
        return out
