from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime, timedelta

from trading_agent.schemas import (
    AccountSnapshot,
    ExecutableOrder,
    Mode,
    RiskDecision,
    Side,
    TradeIntent,
    utcnow,
)
from trading_agent.settings import Settings


class HardRiskGateway:
    """Deterministic. Agents cannot mutate these limits."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.limits = settings.risk
        self._order_times: deque[datetime] = deque()
        self._repeats: dict[str, int] = defaultdict(int)
        self.daily_pnl: float = 0.0
        self.weekly_pnl: float = 0.0
        self.peak_equity: float = settings.starting_cash
        self.turnover: float = 0.0
        self.halted: bool = False
        self.halt_reason: str = ""
        self.kill: bool = False
        self.earnings_symbols: set[str] = set()
        self.news_blackout_symbols: set[str] = set()
        self.market_open: bool = True
        self.data_ok: bool = True
        self.broker_ok: bool = True
        self.reconcile_ok: bool = True
        self.cash_ok: bool = True
        self._session_day = None
        self._session_week = None
        self._day_start_equity: float = settings.starting_cash
        self._week_start_equity: float = settings.starting_cash

    def engage_kill(self, reason: str) -> None:
        self.kill = True
        self.halted = True
        self.halt_reason = reason

    def clear_kill(self) -> None:
        self.kill = False
        if self.halt_reason.startswith("kill"):
            self.halted = False
            self.halt_reason = ""

    def mark_equity(self, equity: float) -> None:
        self.peak_equity = max(self.peak_equity, equity)

    def drawdown(self, equity: float) -> float:
        if self.peak_equity <= 0:
            return 0.0
        return max(0.0, (self.peak_equity - equity) / self.peak_equity)

    def advance_clock(self, now: datetime, equity: float) -> None:
        """Roll daily/weekly counters. Call once per bar with the bar timestamp."""
        day = now.date()
        week = now.isocalendar()[:2]
        if self._session_day is None:
            self._session_day = day
            self._session_week = week
            self._day_start_equity = equity
            self._week_start_equity = equity
        elif day != self._session_day:
            self._session_day = day
            self._day_start_equity = equity
            self.daily_pnl = 0.0
            self.turnover = 0.0
            self._repeats.clear()
            self._order_times.clear()
        if self._session_week is None or week != self._session_week:
            self._session_week = week
            self._week_start_equity = equity
            self.weekly_pnl = 0.0
        self.daily_pnl = equity - self._day_start_equity
        self.weekly_pnl = equity - self._week_start_equity

    def evaluate(
        self,
        intent: TradeIntent,
        account: AccountSnapshot,
        *,
        last_price: float,
        spread_bps: float,
        adv_notional: float,
        data_age_seconds: float,
        forecast_age_seconds: float,
        uncertainty: float,
        sector_exposure: float = 0.0,
        correlated_exposure: float = 0.0,
        now: datetime | None = None,
    ) -> RiskDecision:
        now = now or utcnow()
        reasons: list[str] = []
        limits = self.limits

        if intent.mode == Mode.LIVE and not self.settings.enable_live:
            reasons.append("live mode is not explicitly enabled")
        if self.kill:
            reasons.append("kill switch engaged")
        if self.halted:
            reasons.append(f"system halted: {self.halt_reason}")
        if not self.market_open:
            reasons.append("market closed")
        if not self.data_ok:
            reasons.append("data integrity failure")
        if not self.broker_ok and limits.halt_on_broker_disconnect:
            reasons.append("broker disconnected")
        if not self.reconcile_ok and limits.halt_on_reconcile_fail:
            reasons.append("position reconciliation failed")
        if not self.cash_ok and limits.halt_on_cash_mismatch:
            reasons.append("cash reconciliation failed")
        if data_age_seconds > limits.max_data_age_seconds:
            reasons.append("stale market data")
        if forecast_age_seconds > limits.max_forecast_age_seconds:
            reasons.append("stale forecast")
        if uncertainty > limits.max_model_uncertainty:
            reasons.append("model uncertainty too high")
        if spread_bps > limits.max_spread_bps:
            reasons.append("spread too wide")
        if adv_notional < limits.min_adv_notional:
            reasons.append("insufficient liquidity")
        if intent.symbol in self.earnings_symbols and limits.earnings_blackout:
            reasons.append("earnings blackout")
        if intent.symbol in self.news_blackout_symbols and limits.news_event_blackout:
            reasons.append("news-event blackout")
        if last_price <= 0 or intent.notional <= 0:
            reasons.append("invalid price or notional")
        if intent.notional > limits.max_order_notional:
            reasons.append("order notional exceeds max")
        if self.daily_pnl <= -abs(limits.max_daily_loss):
            reasons.append("max daily loss reached")
        if self.weekly_pnl <= -abs(limits.max_weekly_loss):
            reasons.append("max weekly loss reached")
        dd = self.drawdown(account.equity)
        if dd >= limits.max_drawdown:
            reasons.append("max drawdown reached")
        if account.gross_exposure + intent.notional > account.equity * limits.max_gross_exposure + 1e-6:
            reasons.append("max gross exposure")
        if abs(account.net_exposure) + intent.notional > account.equity * limits.max_net_exposure + 1e-6:
            reasons.append("max net exposure")
        if account.equity > 0 and (account.gross_exposure / account.equity) > limits.max_leverage:
            reasons.append("max leverage")
        pos_value = next((p.market_value for p in account.positions if p.symbol == intent.symbol), 0.0)
        if intent.side == Side.BUY and account.equity > 0:
            if (pos_value + intent.notional) / account.equity > limits.max_single_name_exposure:
                reasons.append("max single-name exposure")
            if intent.notional / account.equity > limits.max_position_pct:
                reasons.append("max position percentage")
        if sector_exposure > limits.max_sector_exposure:
            reasons.append("max sector exposure")
        if correlated_exposure > limits.max_correlated_exposure:
            reasons.append("max correlated exposure")
        if self.turnover + intent.notional / max(account.equity, 1.0) > limits.max_turnover:
            reasons.append("max turnover")
        self._order_times.append(now)
        while self._order_times and now - self._order_times[0] > timedelta(minutes=1):
            self._order_times.popleft()
        if len(self._order_times) > limits.max_orders_per_minute:
            reasons.append("max orders per minute")
        repeat_key = f"{intent.symbol}:{intent.side.value}"
        if self._repeats[repeat_key] >= limits.max_repeated_orders:
            reasons.append("max repeated orders")
        if intent.side == Side.BUY and intent.notional > account.cash + 1e-6:
            reasons.append("insufficient cash")
        if intent.quantity is not None and intent.quantity <= 0:
            reasons.append("illegal quantity")

        allowed = not reasons
        if allowed:
            self._repeats[repeat_key] += 1
        return RiskDecision(
            allowed=allowed,
            reasons=reasons,
            intent_id=intent.intent_id,
            timestamp=now,
            caps_applied={
                "max_order_notional": limits.max_order_notional,
                "max_daily_loss": limits.max_daily_loss,
            },
            resized_notional=None if not allowed else min(intent.notional, limits.max_order_notional),
        )

    def note_fill(self, notional: float, equity: float) -> None:
        self.turnover += abs(notional) / max(equity, 1.0)
        self.mark_equity(equity)
